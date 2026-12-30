"""Where a walk that mixes parts starts if it may start anywhere (`hz441.parts_start`, M57): where what is wished is met best."""

import dataclasses

import numpy as np
import pytest

from hz441.analysis.parts import FLOOR
from hz441.parts import PARTS
from hz441.parts_walk import BAR, PartsWalk, Unfit
from hz441.wishes import Like, Mark, Row, Wishes
from test_parts_walk import BEATS, SONGS, STEADY, check, material
from test_song_rounds import playing as written
from test_wished_chords import playing as in_keys
from test_wished_walks import ROOMY, key, tempo

ONE = dataclasses.replace(ROOMY, variety=1, mix_keys=0)         # the best, and not moved


def starts(m, *rows, options=ONE, follow=0.5, pool=None, like=None, length=None, **changes):
    return PartsWalk.anywhere(m, dataclasses.replace(options, **changes), pool, length, Wishes(rows, length, follow, like=like))


def playing(*songs, **changes):
    m = written(*songs, **changes)
    m.edge["voice"] = np.full(len(m.times), FLOOR, np.float32)
    return m


def song(w) -> int:
    return int(w.material.song[w.row])


def six(**changes):
    """Six songs of 24 bars that are all alike."""
    return playing(*[("C F", 12, 0)] * 6, **changes)


def test_with_the_chords_asked_for():
    m = playing(("C F", 12, 0), ("Am G", 12, 0), ("C F", 12, 0), ("Dm Em", 12, 0))
    w = starts(m, Row("chords", (Mark(0, "Am G"),)), key(Mark(0, 0)))
    assert song(w) == 1 and w.row % 8 == 0 and w.up == 0              # (and where the round begins)


def test_in_the_key_asked_for():
    m = playing(("C F G", 8, 0), ("C F G", 8, 6), ("C F G", 8, 3))
    assert [song(starts(m, key(Mark(0, home)))) for home in (0, 6, 3)] == [0, 1, 2]


def test_moved_by_no_more_than_any_piece():
    m = playing(("C F", 12, 0), ("Am G", 12, 2), ("C F", 12, 1))
    asked = Row("chords", (Mark(0, "Am G"),)), key(Mark(0, 0))
    near, far = (starts(m, *asked, mix_keys=keys) for keys in (1, 2))
    assert song(near) != 1 and (song(far), far.up) == (1, -2)
    far.more(10)
    first = [p for p in far.plan.pieces if p.on == 0]
    assert {p.lane: p.up for p in first} == {"drums": 0, "bass": -2, "rest": -2, "voice": -2}
    assert far.sounding[:BAR].argmax(1).tolist() == [21] * BAR          # (A minor)


def test_it_stays_where_it_is_if_that_is_as_good():
    m = playing(("C F", 12, 0), ("C F", 12, 1), ("C F", 12, 2))
    w = starts(m, Row("chords", (Mark(0, "C F"),)), key(Mark(0, 0)), mix_keys=3)
    assert (song(w), w.up) == (0, 0)


def test_nobody_is_moved_for_nothing():
    """Neither chords nor a key are asked for."""
    assert all(starts(in_keys(["C F"] * SONGS, np.arange(SONGS) % 12), tempo(Mark(0, 100)), mix_keys=3, seed=seed).up == 0 for seed in range(5))


def test_at_the_tempo_asked_for():
    """Of the harmony's songs, or of a steady walk; or the one that is set."""
    m, steady = material(), dataclasses.replace(ONE, mix_steady=True)
    beats = np.median(m.durations.reshape(SONGS, BEATS), axis=1)
    for beat in beats[[0, 3, 9]]:                                       # (songs with all four parts)
        beat, asked = float(beat), tempo(Mark(0, 60 / beat))
        for w in (starts(m, asked), starts(m, asked, options=steady), starts(m, options=dataclasses.replace(steady, mix_beat=beat))):
            assert abs(beats[song(w)] / beat - 1) < 0.01
        not_used = dataclasses.replace(ONE, mix_beat=beat)               # (the tempo is the harmony's)
        assert starts(m, options=not_used).row == starts(m).row


def test_everybody_plays_who_is_to_play():
    m = six()
    for k in range(5):
        m.level[PARTS[k % 4]][k * 96:(k + 1) * 96] = FLOOR
    assert {song(starts(m, seed=seed)) for seed in range(8)} == {5}
    nobody = Row("who", (Mark(0, ""),), "drums")
    assert {song(starts(m, nobody, seed=seed)) for seed in range(20)} == {0, 4, 5}


def test_as_busy_and_as_loud_as_asked_for():
    m = six()
    m.begins = {"bass": np.repeat(np.arange(6), 96).astype(np.float32)}
    assert song(starts(m, Row("busy", (Mark(0, 1.0),), "bass"))) == 5 and song(starts(m, Row("busy", (Mark(0, 0.0),), "bass"))) == 0
    for part in PARTS:
        m.level[part][:] = np.repeat([-10, -4, -10, -10, -10, -10], 96)
    assert song(starts(m, Row("loudness", (Mark(0, 6),)))) == 1


def test_whoever_is_asked_for_the_harmony():
    """If a song has them; else any."""
    m = six()
    m.level["piano"] = np.full(6 * 96, FLOOR, np.float32)
    m.level["piano"][3 * 96:4 * 96] = -12
    who = Row("who", (Mark(0, "piano"),), "rest")
    w = starts(m, who)
    w.more(5)
    assert song(w) == 3 and w.plan.lanes["rest"].pieces[0].source == "piano"


def test_whoever_is_asked_for_and_is_nowhere():
    """What else is asked for counts then."""
    m = playing(("C F", 12, 0), ("Am G", 12, 0), ("C F", 12, 0))
    m.level["piano"] = np.full(3 * 96, FLOOR, np.float32)
    for name in ("piano", "organ"):                             # (in no beat; in no song)
        assert song(starts(m, Row("who", (Mark(0, name),), "rest"), Row("chords", (Mark(0, "Am G"),)), key(Mark(0, 0)))) == 1


def test_any_place_if_nothing_is_wished():
    """Another with another seed, and the same with the same."""
    m = material()
    found = [starts(m, options=ROOMY, seed=seed).row for seed in range(12)]
    assert len({m.song[row] for row in found}) > 6 and found == [starts(m, options=ROOMY, seed=seed).row for seed in range(12)]


def test_one_of_the_best_songs():
    m = in_keys(["C F"] * 8 + ["Am G"] * (SONGS - 8), [0] * SONGS)
    asked = Row("chords", (Mark(0, "C F"),)), key(Mark(0, 0))
    found = {song(starts(m, *asked, variety=5, seed=seed)) for seed in range(12)}
    assert 1 < len(found) and max(found) < 8 and len({song(starts(m, *asked, seed=seed)) for seed in range(12)}) >= 1


def test_only_songs_that_may_play():
    m = six()
    assert {song(starts(m, pool=[102, 104], seed=seed)) for seed in range(8)} == {2, 4}
    assert {song(starts(m, pool=[102, 104], seed=seed, like=Like(102))) for seed in range(8)} == {4}
    with pytest.raises(Unfit, match="no song to mix"):
        starts(m, pool=[102], like=Like(102))
    with pytest.raises(Unfit, match="no song to mix"):
        starts(m, pool=[])


def test_songs_too_short_for_a_whole_piece():
    """It starts all the same."""
    w = starts(playing(*[("C F", 3, 0)] * 6), piece=30.0)
    w.more(5)
    assert w.plan.pieces


def test_for_the_first_wishes_only(monkeypatch):
    """What is asked for before the next change is what counts."""
    m = playing(("C F", 12, 0), ("Am G", 12, 0), ("Dm Em", 12, 0))
    rows = Row("chords", (Mark(0, "Am G"), Mark(4, "Dm Em"))), key(Mark(0, 0))
    assert song(starts(m, *rows, piece=8.0)) == 1


@pytest.mark.parametrize("options", [ROOMY, STEADY], ids=["following", "steady"])
def test_the_walk_goes_on_as_any(options):
    """A start that is moved: the pieces after it follow what sounds."""
    m = in_keys(["C F Am G"] * SONGS, np.arange(SONGS) % 12)
    w = starts(m, Row("chords", (Mark(0, "C F Am G"),)), key(Mark(0, 4)), options=dataclasses.replace(options, piece=8.0), mix_keys=2, follow=1.0, seed=3)
    w.more(60)
    check(m, w)
    assert w.up != 0 or m.chord[w.row] == 4
    assert np.nanmean(w.plan.did.fit) > 0.8

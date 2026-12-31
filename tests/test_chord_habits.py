"""Which chord mostly comes after another in the songs of a walk, and where some that are written can be heard (`hz441.analysis.chord_habits`, M57)."""

import dataclasses

import numpy as np
import pytest

from hz441.analysis.chord_habits import MOST, Next, examples, habits
from hz441.written_chords import chord
from test_song_rounds import playing

C, F, G, AM = (chord(name) for name in ("C", "F", "G", "Am"))


def after(name, *songs, pool=None, **changes):
    """[(what comes after a chord, how often in per cent, in how many songs)]."""
    m = playing(*songs, **changes)
    found = habits(m, np.ones(len(songs), bool) if pool is None else np.array(pool))
    return [(one.chord, round(100 * one.share), one.songs) for one in found.get(chord(name), [])]


# --- habits -----------------------------------------------------------------------------------------------


def test_what_comes_after_a_chord():
    """The most frequent first; each change counts, however often a song has it."""
    songs = ("C F C G", 4, 0), ("C G Am F", 2, 0)
    assert after("C", *songs) == [(G, 60, 2), (F, 40, 1)] and after("G", *songs) == [(C, 60, 1), (AM, 40, 1)]
    assert after("Am", *songs) == [(F, 100, 1)] and after("E", *songs) == []


@pytest.mark.parametrize("up", [0, 1, 6, 11])
def test_it_is_told_in_c_whatever_the_songs_key(up):
    assert after("G", ("C G Am F", 4, up)) == [(AM, 100, 1)]


def test_a_chord_that_stays_is_no_change():
    assert after("C", ("C C F F", 4, 0)) == [(F, 100, 1)]


def test_what_is_shorter_than_half_a_bar_is_passed_over():
    """A beat of another chord on the way from C to F is most likely a slip; two beats are a chord."""
    assert after("C", ("C C E F | F", 6, 0), ("C F", 6, 0)) == [(F, 100, 2)]
    assert [chord_ for chord_, *_ in after("C", ("C E | F |", 6, 0))] == [chord("E")]


def test_a_pause_parts_two_chords():
    """Of a beat it does not, of two or more it does."""
    assert after("C", ("C C - F | F", 6, 0)) == [(F, 100, 1)] and after("C", ("C - | F |", 6, 0)) == [] == after("C", ("C - F -", 6, 0))


def test_not_from_a_song_into_the_next():
    assert after("F", ("C F", 1, 0), ("G G", 1, 0)) == []


def test_only_the_songs_that_may_play():
    songs = ("C F", 4, 0), ("C G", 4, 0)
    assert after("C", *songs, pool=[False, True]) == [(G, 100, 1)] and habits(playing(*songs), np.zeros(2, bool)) == {}


def test_versions_are_one_song():
    assert after("C", ("C F", 4, 0), ("C F", 4, 0), names=[("A", "One")] * 2) == [(F, 100, 1)]


def test_as_often_as_another():
    """In the order of the chords then, so that it is always the same."""
    assert habits(playing(("C G C F", 1, 0), ("C F C G", 1, 0)), np.ones(2, bool))[C] == [Next(F, 0.5, 2), Next(G, 0.5, 2)]


# --- examples ---------------------------------------------------------------------------------------------


def heard(text, *songs, pool=None, **changes):
    m = playing(*songs, **changes)
    return examples(m, pool, text)


def test_where_some_chords_are_heard():
    """From the first beat of the first to the last of the last, in the key that the song has; half a second a beat."""
    one, = heard("G Am", ("C G Am F", 2, 3))
    assert one[:4] == (100, 2.0, 6.0, 3) and one.fit == pytest.approx(0.76, abs=1e-3)
    assert [one.start for one in heard("Dm C", ("C G Am F", 2, 0))] == []


def test_each_song_at_its_best_place_and_the_clearest_song_first():
    m = playing(("C F", 8, 0), ("C F", 8, 5), ("G G", 8, 0))
    m.chances[:] = m.chances * 0.9
    m.chances[16:24] /= 0.9                         # the first song's fifth and sixth bar,
    m.chances[8 * 8 + 32:8 * 8 + 40] *= 1.2         # and the second's ninth and tenth, which are clearer
    m = dataclasses.replace(m)
    found = examples(m, None, "C F")
    assert [(one.track_id, one.start, one.key) for one in found] == [(101, 16.0, 5), (100, 8.0, 0)]


def test_a_dash_is_any_chord():
    assert len(heard("C - Am", ("C G Am F", 2, 0), ("C F Am F", 2, 0))) == 2 and len(heard("C G Am", ("C G Am F", 2, 0), ("C F Am F", 2, 0))) == 1


def test_only_songs_of_the_pool_and_one_of_each_name():
    songs = [("C F", 4, 0)] * 3
    assert [one.track_id for one in heard("C F", *songs, pool=[101, 102])] == [101, 102] and heard("C F", *songs, pool=[]) == []
    assert len(heard("C F", *songs, names=[("A", "One"), ("A", "One"), ("B", "One")])) == 2


def test_not_all_of_many_songs():
    assert len(heard("C F", *[("C F", 4, 0)] * (MOST + 3))) == MOST


def test_no_more_than_eight_bars_of_a_long_round():
    one, = heard("C F C G Am F Dm G Em Em Em Em", ("C F C G Am F Dm G C C C C", 2, 0))
    assert one.end - one.start == 16.0


def test_a_song_that_is_too_short():
    assert heard("C F C G", ("C F", 1, 0)) == []

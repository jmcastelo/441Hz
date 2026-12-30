"""What is known of the songs that a mixed walk could be like (`hz441.gui.like_songs`, M57): asked of the planning thread, some at a time."""

from types import SimpleNamespace

import numpy as np
import pytest

import hz441.analysis.structure
from hz441.gui import like_songs
from hz441.gui.like_songs import SLICE, LikeSong, LikeSongs, _about, _which, _written
from hz441.like_song import Outline
from hz441.wishes import Like
from helpers import said
from test_like_song import marks
from test_mixer import app  # noqa: F401 - fixture
from test_song_rounds import playing
from test_walk_chords import SPACE, TRACKS, Planner, Track


@pytest.fixture
def songs(app):  # noqa: F811
    made = LikeSongs(Planner(), lambda: made.walk, lambda: made.keys)
    made.walk, made.keys = (SPACE, TRACKS, None), 2
    made.said, made.got = said(made.changed), said(made.written)
    return made


def song(track_id: int) -> LikeSong:
    return LikeSong(track_id, "Somebody", f"Song {track_id}", 100.0, 0.5, (("A", 100.0),))


def answer(songs, *found, at=-1) -> tuple:
    """What was asked last is answered so; returns what it was about."""
    what = songs.planner.asked[at][0]
    songs.planner.answered.emit(what, *(found or (None,)))
    return what[2]


# --- asked, and answered ------------------------------------------------------------------------------


def test_some_at_a_time_and_the_next_when_they_are_done(songs):
    ids = list(range(2 * SLICE + 3))
    assert songs.left is None and songs.songs == []
    songs.begin()
    songs.begin()
    assert len(songs.planner.asked) == 1 and songs.planner.asked[0][1:3] == (SPACE, TRACKS)
    assert answer(songs, ids) is None and songs.left == ids and len(songs.said) == 1
    for k in range(3):
        assert len(songs.planner.asked) == k + 2
        some = answer(songs, [song(tid) for tid in ids[k * SLICE:(k + 1) * SLICE]])
        assert list(some) == ids[k * SLICE:(k + 1) * SLICE] and songs.left == ids[(k + 1) * SLICE:]
    assert [one.track_id for one in songs.songs] == ids and len(songs.said) == 4 == len(songs.planner.asked)


def test_no_more_once_nobody_looks(songs):
    """And from there on when somebody does again."""
    songs.begin()
    answer(songs, list(range(25)))
    songs.rest()
    answer(songs, [song(0)])
    assert len(songs.planner.asked) == 2 and len(songs.songs) == 1 and len(songs.left) == 15
    songs.begin()
    assert len(songs.planner.asked) == 3 and answer(songs, []) == tuple(range(10, 20)) and len(songs.songs) == 1


def test_all_known_nothing_is_asked(songs):
    songs.begin()
    answer(songs, [1])
    answer(songs, [song(1)])
    songs.rest()
    songs.begin()
    assert len(songs.planner.asked) == 2 and songs.songs == [song(1)]


@pytest.mark.parametrize("change", ["space", "pool", "read", "keys"])
def test_asked_again_for_other_songs(songs, change):
    """Or by other keys, or if they were heard again; an answer that comes too late is none."""
    songs.begin()
    answer(songs, [1, 2])
    if change == "read":
        songs.planner.read += 1
    elif change == "keys":
        songs.keys = 3
    else:
        songs.walk = (object() if change == "space" else SPACE, TRACKS, None if change == "space" else [2, 1])
    songs.begin()
    assert songs.songs == [] and songs.left is None and len(songs.planner.asked) == 3
    answer(songs, [song(1)], at=1)
    assert songs.songs == [] and songs.left is None and len(songs.planner.asked) == 3 and len(songs.said) == 1
    answer(songs, [2])
    assert songs.left == [2] and len(songs.planner.asked) == 4


def test_the_same_songs_in_another_order_are_no_others(songs):
    songs.walk = (SPACE, TRACKS, [1, 2])
    songs.begin()
    answer(songs, [1, 2])
    songs.walk = (SPACE, TRACKS, [2, 1])
    songs.begin()
    assert songs.left == [1, 2]


def test_nothing_could_be_read(songs):
    """There are none then, rather than being read for ever."""
    songs.begin()
    answer(songs)
    assert songs.left == [] == songs.songs and len(songs.planner.asked) == 1


def test_a_slice_that_could_not_be_read(songs):
    """Its songs are not there; the others are."""
    songs.begin()
    answer(songs, list(range(12)))
    answer(songs)
    answer(songs, [song(11)])
    assert songs.songs == [song(11)] and songs.left == []


def test_the_answers_of_others_are_none(songs):
    songs.begin()
    for what in ("plan", ("a", "b"), (object(), songs._key, None)):
        songs.planner.answered.emit(what, [1, 2])
    assert songs.left is None and not songs.said and not songs.got


def test_without_a_space_nothing_is_asked(songs):
    songs.walk = None
    songs.begin()
    songs.write(1, (), (), "same")
    assert not songs.planner.asked


# --- a song, as wishes --------------------------------------------------------------------------------


def test_what_a_song_does_is_asked_for(songs):
    songs.write(7, ("chords",), (), "same")
    assert answer(songs, ("wishes", 3)) == 7 and songs.got == [(7, "wishes", 3)] and not songs.said
    songs.write(8, ("chords",), (), "same")
    answer(songs)
    assert songs.got[1:] == [(8, None, 0)]


def test_it_does_not_disturb_the_list(songs):
    """The answers come in any order."""
    songs.begin()
    songs.write(7, (), (), "same")
    answer(songs, ("wishes", 0))
    assert songs.left is None
    answer(songs, [7], at=0)
    assert songs.left == [7] and len(songs.planner.asked) == 3


# --- what is found out ----------------------------------------------------------------------------------


@pytest.fixture
def space(monkeypatch):
    """Four songs of 32 bars, in four sections; the third has none, and the fourth is not in the collection."""
    asked = []
    monkeypatch.setattr(hz441.analysis.structure, "track_structure", lambda emb, tid: asked.append((emb, tid)) or SimpleNamespace(
        parts=[] if tid == 102 else [SimpleNamespace(label=letter, start=32 * k, beats=32) for k, letter in enumerate("ABAB")]))
    m = playing(*[("C F", 16, 0)] * 4)
    m.edge["voice"] = np.full(len(m.times), -15.0, np.float32)
    m.begins = {}
    return SimpleNamespace(m=m, tracks={100: Track("B", "One"), 101: Track("a", "Two"), 102: Track(None, None)}, asked=asked)


def test_which_songs_there_are(space):
    """By artist and title, as people see them; only those that may play, and are in the collection."""
    assert _which(space.m, space.tracks, None) == [102, 101, 100] and _which(space.m, space.tracks, [100, 102, 103]) == [102, 100]


def test_what_is_told_of_a_song(space):
    """What has no sections is not in the list."""
    one, two = _about(space.m, SPACE, space.tracks, None, [100, 102, 101], 2)
    assert one == LikeSong(100, "B", "One", 64.0, one.well, (("A", 16.0), ("B", 16.0), ("A", 16.0), ("B", 16.0)))
    assert (two.track_id, two.artist) == (101, "a") and one.well == pytest.approx(3 / 5 * 0.76)              # (three others, not five, have it)
    assert space.asked == [(SPACE, 100), (SPACE, 102), (SPACE, 101)]


def test_how_well_by_the_songs_that_may_play(space, monkeypatch):
    asked = []
    monkeypatch.setattr(like_songs, "how_well", lambda m, pool, found, keys: asked.append((pool.tolist(), list(found), keys)) or dict.fromkeys(found, 0.5))
    assert _about(space.m, SPACE, space.tracks, [100, 103], [101], 3)[0].well == 0.5
    assert asked == [([True, False, False, True], [1], 3)]


def test_a_song_as_wishes(space, monkeypatch):
    monkeypatch.setattr(like_songs, "fades", lambda o: 6 if isinstance(o, Outline) else 0)
    wishes, bars = _written(space.m, SPACE, 100, ("section", "chords", "ending"), ("voice",), "same")
    assert wishes.like == Like(100, 0.0, ("voice",)) and wishes.back == "same" and bars == 6 and wishes.length == 64
    assert [letter for _, letter in marks(wishes, "section")] == ["A", "B", "A", "B"] and wishes.row("chords")
    assert _written(space.m, SPACE, 100, ("section",), (), "same")[1] == 0 and _written(space.m, SPACE, 102, (), (), "same") is None

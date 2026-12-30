"""Which chords songs play again and again, and those of their sections (`hz441.analysis.song_rounds`, M57), over songs whose chords are known."""

import numpy as np
import pytest

from hz441.analysis.harmony import NONE
from hz441.analysis.song_rounds import most, of_bars, of_sections, rounds
from hz441.parts import PARTS
from hz441.parts_walk import BAR, Material
from hz441.written_chords import by_the_beat


def playing(*songs, names=None, first=None) -> Material:
    """Songs that play some chords, as they are written, each so many times and so many semitones higher: (text, times, up)."""
    chords = [np.concatenate([_up(by_the_beat(text), up) for _ in range(times)]) for text, times, up in songs]
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in chords])])
    chord, n = np.concatenate(chords), int(offsets[-1])
    chances = np.full((n, 25), 0.01, np.float32)
    chances[np.arange(n), chord] = 0.76
    at = np.concatenate([np.arange(len(c)) for c in chords])
    place = (at - (0 if first is None else first)) % BAR
    m = Material(offsets=offsets, track_ids=np.arange(100, 100 + len(songs)), times=at * 0.5, durations=np.full(n, 0.5), audible=np.ones(n, bool), chances=chances,
                 place=place, group=np.full(n, BAR), sure=np.ones(n), level={part: np.full(n, -10.0, np.float32) for part in PARTS}, edge={},
                 groove=np.zeros((n, 3)), loud=np.full(len(songs), -20.0), tuning=np.zeros(len(songs)), ready=np.ones(len(songs), bool), **({} if names is None else {"titles": names}))
    return m


def _up(chords, by):
    return np.where(chords == NONE, NONE, (chords % 12 + by) % 12 + chords // 12 * 12)


def found(*songs, pool=None, **changes):
    m = playing(*songs, **changes)
    return rounds(m, np.ones(len(songs), bool) if pool is None else np.array(pool))


def told(*songs, **changes) -> list:
    return [(one.text, one.bars, one.songs) for one in found(*songs, **changes)]


# --- the chord of a bar ---------------------------------------------------------------------------------


@pytest.mark.parametrize("bar, chord", [("C", 0), ("C F |", 0), ("- F |", 5), ("C F F G |", 5), ("C F G C |", 0), ("- - G - |", 7)])
def test_the_chord_of_most_beats(bar, chord):
    assert most(by_the_beat(bar))[0] == chord


def test_no_chord_only_where_there_is_none():
    assert most(np.full(4, NONE)).tolist() == [NONE] * 4 and most(np.zeros(0, int)).tolist() == []
    assert most(np.array([NONE, NONE, 3])).tolist() == [3, 3, 3]                 # (the last bars of a song are cut short)


# --- rounds ---------------------------------------------------------------------------------------------


def test_a_round_is_heard_twice_running():
    assert told(("C G Am F", 2, 0)) == [("C G Am F", 4, 1)] and told(("C G Am F", 1, 0)) == []


@pytest.mark.parametrize("text, bars", [("C F", 2), ("C C F F", 4), ("C Em F F Dm F G G", 8)])
def test_two_four_or_eight_bars(text, bars):
    assert told((text, 3, 0))[0] == (text, bars, 1)


def test_what_repeats_sooner_is_counted_there():
    """C F four times is no round of four bars, nor of eight; and one chord for ever is none at all."""
    assert told(("C F", 16, 0)) == [("C F", 2, 1)] and told(("C C C C", 16, 0)) == []


def test_bars_without_a_chord_are_no_round():
    assert told(("C - F G", 4, 0)) == []


@pytest.mark.parametrize("up", [0, 1, 7, 11])
def test_it_is_told_in_c_whatever_the_songs_key(up):
    assert told(("C G Am F", 4, up)) == [("C G Am F", 4, 1)]


def test_where_it_begins_says_little():
    """Songs that go through the same from other chords on, and in other keys, are of one round; that of most songs comes first."""
    songs = ("C G Am F", 4, 0), ("G Am F C", 4, 3), ("Am F C G", 4, 8), ("C C F F", 4, 0)
    assert told(*songs) == [("C G Am F", 4, 3), ("C C F F", 4, 1)]
    assert found(*songs)[0].places == (0, 64, 128)                   # where each begins it


def test_one_that_could_lie_in_two_keys():
    """C F in C major and G C in G major are the same; written as most have it."""
    assert told(("C F Dm F G Em Am C", 1, 0), ("C F", 6, 0), ("C G", 6, 0), ("C F", 6, 2))[0] == ("C F", 2, 3)


def test_a_minor_round_is_written_from_am():
    assert told(("Am Dm E Am", 4, 2)) == [("Am Am Dm E", 4, 1)] and told(("Dm E Am F", 4, 0)) == [("Am F Dm E", 4, 1)]


def test_it_begins_where_the_home_chord_stays_longest():
    assert told(("C F C C F F G G", 3, 0))[0][0] == "C C F F G G C F" and told(("F G Am Dm Am Am", 1, 0), ("Dm E Am F Am Am Dm F", 3, 0))[0][0] == "Am Am Dm F Dm E Am F"


def test_a_song_counts_once():
    """However often it plays a round, and if it is there twice."""
    twice = ("C G Am F", 3, 0), ("Dm Dm Em Em", 1, 0), ("C G Am F", 3, 0)
    assert told(*twice)[0][2] == 3 - 1 and told(*twice, names=[("A", "One"), ("A", "Two"), ("A", "One")])[0][2] == 1


def test_the_one_that_is_played_more_comes_first():
    """Of those of as many songs: counted by how often it is gone through, not by the bars from which one could."""
    assert told(("C G Am F", 5, 0), ("C F", 6, 0)) == [("C F", 2, 1), ("C G Am F", 4, 1)]


def test_only_the_songs_that_may_play():
    songs = ("C G Am F", 4, 0), ("C C F F", 4, 0)
    assert [one.text for one in found(*songs, pool=[False, True])] == ["C C F F"] and found(*songs, pool=[False, False]) == []


def test_a_round_does_not_go_from_a_song_into_the_next():
    assert told(("C G Am F", 1, 0), ("C G Am F", 1, 0)) == []


def test_bars_begin_where_the_songs_do():
    """A song with two beats before its first bar."""
    m = playing(("C G Am F", 4, 0))
    shifted = playing(("- C | C G | G Am | Am F | F C | C G | G Am | Am F | F -", 1, 0), first=2)
    assert [one.text for one in rounds(shifted, np.ones(1, bool))] == ["C G Am F"] == [one.text for one in rounds(m, np.ones(1, bool))]


# --- the chords of a section ------------------------------------------------------------------------------


def bars(text, times=1):
    return np.tile(by_the_beat(text), times).reshape(-1, BAR)


@pytest.mark.parametrize("text, times, out", [
    ("C F", 4, "C F"), ("C C F F", 2, "C C F F"), ("C | Am F | G", 1, "C | Am F | G"), ("C", 8, "C"), ("C G Am F Dm Dm G G", 1, "C G Am F Dm Dm G G"),
    ("C F | G | C F | Am", 2, "C F | G | C F | Am")])
def test_what_repeats_is_written_once(text, times, out):
    assert of_bars(bars(text, times)) == out


def test_one_chord_in_ten_may_be_otherwise():
    """What is there most often counts; and with more than that it is all written."""
    chords = bars("C G Am F", 5)                                                # 40 halves
    chords[6, :] = 14                                                           # two of them
    assert of_bars(chords) == "C G Am F"
    chords[9:11, :] = 2
    assert of_bars(chords) == " ".join(["C G Am F", "C G Dm F", "C D D F", "C G Am F", "C G Am F"])


def test_beats_without_a_chord():
    """The other half of the bar says it; and where nothing sounds, anything may."""
    assert of_bars(bars("C - | - F | - | G")) == "C F – G" and of_bars(np.full((2, 4), NONE)) is None and of_bars(np.zeros((0, 4), int)) is None


def test_a_long_section_ends_somewhere():
    from hz441.written_chords import MOST, read
    assert len(read(of_bars(np.random.default_rng(0).integers(0, 24, (MOST + 9, 1)).repeat(BAR, 1)))) == MOST


def test_the_sections_of_a_song():
    """In the song's key, by their whole bars; without those that have no chord."""
    m = playing(("C C C C", 1, 5), ("C G Am F C G Am F Dm Dm Em Em G G C C - - - -", 1, 3))
    key, parts = of_sections(m, 1, [("A", 0, 32), ("B", 32, 32), ("C", 64, 16), ("D", 79, 1)])
    assert key == 3 and [(one.letter, one.text) for one in parts] == [("A", "C G Am F"), ("B", "Dm Dm Em Em G G C C")]
    assert [(one.start, one.end) for one in parts] == [(0, 16), (16, 32)]


def test_a_section_that_begins_within_a_bar():
    m = playing(("C G Am F C G Am F", 1, 0))
    assert of_sections(m, 0, [("A", 2, 16)])[1][0].text == "G Am F C"           # (the first whole bar is the second)


def test_bars_of_three_are_not_written():
    m = playing(("C G Am F", 4, 0))
    m.group[:32] = 3
    assert [one.text for one in of_sections(m, 0, [("A", 0, 32), ("B", 32, 32)])[1]] == ["C G Am F"]

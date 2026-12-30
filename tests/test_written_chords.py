"""Chords as one writes them for a mixed walk (`hz441.written_chords`, M57)."""

import numpy as np
import pytest

from hz441.analysis.harmony import NONE, chord_name
from hz441.written_chords import MOST, TONICS, by_the_beat, chord, name_in, read, sounding, tidy, written

C, F, G, AM, DM, E = 0, 5, 7, 21, 14, 4


# --- one chord ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("word, number", [("C", C), ("Am", AM), ("am", AM), ("F#", 6), ("Gb", 6), ("B♭", 10), ("Cb", 11), ("Bbm", 22), ("C♯m", 13)])
def test_a_chord_by_its_name(word, number):
    assert chord(word) == number


@pytest.mark.parametrize("word, number", [
    ("G7", G), ("Cmaj7", C), ("CΔ", C), ("CM7", C), ("Csus4", C), ("Cadd9", C), ("C+", C), ("G7(b9)", G), ("G7#5", G), ("C/E", C), ("Am9/E", AM), ("Am/G#", AM),
    ("Bdim", 23), ("Bm7b5", 23), ("Bø", 23), ("C°7", 12), ("Dmin7", DM), ("D-7", DM), ("Dmi", DM), ("C6", C)])
def test_richer_chords_count_as_their_plain_ones(word, number):
    assert chord(word) == number


@pytest.mark.parametrize("word", ["-", "–", "?", "N.C.", "nc"])
def test_a_place_where_anything_may_sound(word):
    assert chord(word) == NONE


@pytest.mark.parametrize("word", ["H", "x", "Cx", "C/", "7", "Amm", "C/H"])
def test_what_is_no_chord(word):
    with pytest.raises(ValueError, match=f"“{word}” is no chord"):
        chord(word)


def test_every_name_is_read_as_what_it_names():
    assert [chord(chord_name(c, short=True)) for c in range(25)] == list(range(25))


# --- a text ---------------------------------------------------------------------------------------------


def test_one_chord_is_a_bar():
    assert read(" C  F C G ") == ((C,), (F,), (C,), (G,))


def test_lines_divide_the_bars():
    """Also at the ends; and with one, what stands between two is one bar."""
    assert read("C | Am F | G") == read("| C | Am F | G |") == ((C,), (AM, F), (G,)) and read("C F |") == ((C, F),) and read("C F C G |") == ((C, F, C, G),)


@pytest.mark.parametrize("text, why", [("", "no chord is written"), ("- - -", "no chord is written"), ("|", "no chord is written"), ("C F G |", "one, two or four"),
                                       ("C F C G C | F", "one, two or four"), ("C " * (MOST + 1), f"more than {MOST} bars"), ("C hm", "“hm” is no chord")])
def test_what_cannot_be_read_says_why(text, why):
    with pytest.raises(ValueError, match=why):
        read(text)


def test_as_many_bars_as_there_may_be():
    assert len(read("C " * MOST)) == MOST


@pytest.mark.parametrize("text, tidied", [("c   f c g7", "C F C G"), ("|C|am F|G|", "C | Am F | G"), ("C F |", "C F |"), ("C | F", "C F"), ("C nc", "C –"), ("Gb", "F♯")])
def test_the_same_is_always_written_alike(text, tidied):
    assert tidy(text) == tidied == tidy(tidied) and read(text) == read(tidied)


def test_beat_by_beat():
    beats = by_the_beat("C | Am F | C F G -")
    assert beats.tolist() == [C] * 4 + [AM] * 2 + [F] * 2 + [C, F, G, NONE] and not beats.flags.writeable


# --- as they sound in a key -----------------------------------------------------------------------------


@pytest.mark.parametrize("key, names", [(0, "C G Am F E"), (1, "D♭ A♭ B♭m G♭ F"), (3, "E♭ B♭ Cm A♭ G"), (4, "E B C♯m A G♯"), (6, "F♯ C♯ D♯m B A♯"), (11, "B F♯ G♯m E D♯")])
def test_the_names_that_belong_to_a_key(key, names):
    """Its own letters: D♭ has flats and E sharps, though the chords of songs have one name each."""
    assert sounding("C G Am F E", key) == names


def test_odd_names_are_not_used():
    """F♯ in B major would be E♯, and E♭ in D♭ major F♭."""
    assert sounding("F# F#m", 11) == "F Fm" and sounding("Eb", 1) == "E" and sounding("Ab", 1) == "A" and sounding("C - |", 1) == "D♭ – |"


@pytest.mark.parametrize("key", range(12))
def test_every_name_is_that_of_the_chord_that_sounds(key):
    for c in range(24):
        assert chord(name_in(c, key)) == (c % 12 + key) % 12 + c // 12 * 12
    assert name_in(C, key) == TONICS[key] and name_in(NONE, key) == "–"


def test_what_is_written_is_read_again():
    rng = np.random.default_rng(1)
    for _ in range(50):
        bars = tuple(tuple(int(c) for c in rng.integers(0, 25, rng.choice([1, 2, 4]))) for _ in range(rng.integers(1, 9)))
        if any(c != NONE for bar in bars for c in bar):
            assert read(written(bars)) == bars

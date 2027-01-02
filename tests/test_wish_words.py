"""What one wishes of a mixed walk, in words (`wish_words`): moments as they are typed and read, keys and the steps between them, marks."""

import pytest

from hz441 import wish_words as W
from hz441.lanes import lane_names
from hz441.sections import Section
from hz441.who_can import Span
from hz441.wishes import Mark, Row

LANES = lane_names()


@pytest.mark.parametrize("text, seconds", [("1:12", 72), ("72", 72), (" 0:05 ", 5), ("1:12.5", 72.5), ("1:12,5", 72.5), ("90:00", 5400), ("7.", 7)])
def test_a_moment_typed(text, seconds):
    assert W.moment(text) == seconds


@pytest.mark.parametrize("text", ["", "soon", "1:", ":12", "1:2:3", "-5", "40 %"])
def test_no_moment(text):
    assert W.moment(text) is None


def test_a_moment_read():
    """In the nearest second, with its share of a walk that has a length."""
    assert (W.clock(59.9), W.clock(61), W.clock(-3)) == ("0:59", "1:01", "0:00")
    assert W.at(71.6, 150) == "1:12 (48 %)" and W.at(71.6, None) == "1:12"


@pytest.mark.parametrize("back, said", [
    ("same", "A again: the same as at 0:16"), ("variation", "A again: a variation of what is at 0:16"),
    ("relative", "A again: a relative of what is at 0:16"), ("new", "A again: something new; only what is asked for is as at 0:16")])
def test_how_a_section_comes_back(back, said):
    first = Section("A", 15.6, 40, 0)
    assert W.comes_back(first, back) == "" and W.comes_back(Section("A", 60, 84.4, 2, first), back) == said


def test_every_way_to_come_back_has_a_name():
    assert set(W.BACK) == set(W.CAME) == {"same", "variation", "relative", "new"}


def test_every_key_and_step_has_a_name():
    """Twelve keys; from each to every other a step, up or down, whichever is nearer."""
    assert len(set(W.KEYS)) == 12 and W.KEYS[0] == "C / Am" and W.KEYS[9] == "A / F♯m"
    assert {step % 12 for step in W.STEPS} == set(range(1, 12)) and all(abs(step) <= 7 for step in W.STEPS)
    assert W.step_name(7) == "a fifth up" and W.step_name(-5) == "a fifth up" and W.step_name(5) == "a fifth down"
    assert W.step_name(9) == "a minor third down" and W.step_name(0) == "the same key" and W.step_name(-6) == "a tritone away"


@pytest.mark.parametrize("what, value, said", [
    ("tempo", 108.0, "108"), ("tempo", None, "free"), ("loudness", 3.0, "+3 dB"), ("loudness", -6.0, "−6 dB"), ("loudness", 0.0, "as usual"),
    ("loudness", 0.4, "as usual"), ("busy", 0.2, "calm"), ("busy", 0.35, "medium"), ("busy", 0.65, "medium"), ("busy", 0.8, "busy"),
    ("who", "", "nobody"), ("who", "voice", "Voice"), ("who", "saxophone,trumpet", "Saxophone or Trumpet"), ("who", None, "free")])
def test_a_value_in_words(what, value, said):
    assert W.value_name(what, value) == said


def test_rows_are_named_after_their_lanes():
    assert W.row_name("tempo", "", LANES) == "Tempo" and W.row_name("busy", "bass", LANES) == "Bass: how busy"
    assert W.row_name("who", "voice", LANES | {"voice": "Tune"}) == "Tune: who plays"
    assert W.row_name("who", "voice", LANES, short=True) == "Voice: who" and W.row_name("busy", "bass", LANES, short=True) == "Bass: how busy"


def test_a_key_in_words():
    """A step says how far; and which key that is, once it is known."""
    row = Row("key", (Mark(0, 9), Mark(60, 7, step=True), Mark(90)))
    assert W.mark_name(row, 0, 9) == "A / F♯m" and W.mark_name(row, 1) == "a fifth up"
    assert W.mark_name(row, 1, 4) == "E / C♯m (a fifth up)" and W.mark_name(row, 2) == "free"


def test_chords_in_words():
    """And, once it is known, in which key they sound, with the names that they have there."""
    row = Row("chords", (Mark(20, "C G Am F"), Mark(60)))
    assert W.mark_name(row, 0, 1) == "C G Am F (in D♭ / B♭m)" and W.mark_name(row, 0) == W.mark_name(row, 0, 0) == "C G Am F" and W.mark_name(row, 1, 1) == "free"
    assert W.told(row, 0, LANES, 100) == "Chords: C G Am F, again and again, from 0:20 (20 %)" and W.told(row, 1, LANES, 100, 1) == "Chords: free from 1:00 (60 %)"
    assert W.told(row, 0, LANES, 100, 1) == "Chords: C G Am F, again and again, in D♭ / B♭m: D♭ A♭ B♭m G♭, from 0:20 (20 %)"
    assert W.told(row, 0, LANES, 100, 0) == "Chords: C G Am F, again and again, in C / Am, from 0:20 (20 %)"


def test_a_solo_in_words():
    row = Row("who", (Mark(0, "saxophone", along=True), Mark(9, "saxophone"), Mark(20, "")), "voice")
    assert [W.mark_name(row, k) for k in range(3)] == ["Saxophone + its harmony", "Saxophone", "nobody"]


def test_a_mark_in_full():
    tempo = Row("tempo", (Mark(72, 108.0, glide=True), Mark(140, 115.0), Mark(145)))
    assert W.told(tempo, 0, LANES, 150) == "Tempo: 108 beats a minute from 1:12 (48 %), gliding to 115 at 2:20 (93 %)"
    assert W.told(tempo, 1, LANES, None) == "Tempo: 115 beats a minute from 2:20" and W.told(tempo, 2, LANES, None) == "Tempo: free from 2:25"
    assert W.told(Row("busy", (Mark(0, 0.2), Mark(9)), "bass"), 0, LANES, None) == "Bass: how busy: calm (20 %) from 0:00"
    assert W.told(Row("busy", (Mark(9),), "bass"), 0, LANES, None) == "Bass: how busy: free from 0:09"
    assert W.told(Row("key", (Mark(5, 0),)), 0, LANES, 10, 0) == "Key: C / Am from 0:05 (50 %)"


@pytest.mark.parametrize("songs, alone, without, words", [
    (43, 43, None, "43 songs can do this"),
    (1, 1, None, "1 song can do this"),
    (0, 0, None, "No song can do this"),
    (12, 32, None, "32 songs can do this, 12 of them together with all else that is asked for here"),
    (0, 32, (("tempo", ""), 31), "32 songs can do this, none of them together with all else that is asked for here; 31 without the row Tempo"),
    (2, 32, (("busy", "bass"), 9), "32 songs can do this, 2 of them together with all else that is asked for here; 9 without the row Bass: how busy"),
    (40, None, None, ""), (None, None, None, "")])
def test_how_many_songs_can(songs, alone, without, words):
    """If they are few, what to change; nothing where nothing is asked for, or silence."""
    assert W.songs_can(Span(0, 60, songs, alone, None, without), LANES) == words


def test_before_songs_are_counted():
    assert W.songs_can(None, LANES) == ""

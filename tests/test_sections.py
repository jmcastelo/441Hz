"""The sections of a walk, and what comes back with them (`hz441.sections`)."""

import dataclasses
import math

import pytest

from hz441.sections import falls, sections, times, unfolded
from hz441.wishes import Mark, Row, Wishes

SONG = Row("section", (Mark(0, "A"), Mark(30, "B"), Mark(60, "A"), Mark(90, "B"), Mark(120, "C"), Mark(150, "B")))


def letters(*pairs):
    return Row("section", tuple(Mark(at, letter) for at, letter in pairs))


def loud(*marks):
    return Row("loudness", tuple(marks))


def written(section, row, length=180):
    """The marks of a row once the sections are written out."""
    return unfolded(Wishes((section, row), length)).wishes.row(row.what, row.lane).marks


def tells(section, row, length=180):
    """The same as (s, value), a glide with a ~."""
    return [(round(m.at, 2), m.value if m.value is None else round(m.value, 2), *("~" * m.glide)) for m in written(section, row, length)]


# --- the sections themselves --------------------------------------------------------------------------


def test_a_letter_that_was_there_comes_back():
    found = sections(Wishes((SONG,), 180))
    assert [(one.letter, one.start, one.end) for one in found][-2:] == [("C", 120, 150), ("B", 150, 180)]
    assert [one.first and one.first.start for one in found] == [None, None, 0, 30, None, 30] and [one.mark for one in found] == list(range(6))


def test_the_walk_can_be_without_a_section_for_a_while():
    row = Row("section", (Mark(10, "A"), Mark(20), Mark(40, "A")))
    assert [(one.start, one.end) for one in sections(Wishes((row,)))] == [(10, 20), (40, math.inf)]


def test_no_sections():
    wishes = Wishes((loud(Mark(5, 3)),), 60)
    assert sections(wishes) == () and unfolded(wishes).wishes is wishes and unfolded(wishes).origin(wishes.rows[0], 0) == (0, "own")


@pytest.mark.parametrize("end, starts", [(60, [30]), (59, [30]), (45, [30]), (61, [30]), (62, [30, 60]), (100, [30, 60, 90])],
                         ids=["as long", "a little less", "half", "a little more", "more", "more than twice"])
def test_a_longer_return_begins_anew(end, starts):
    one = sections(Wishes((letters((0, "A"), (30, "A")),), end))[1]
    assert times(one) == starts


def test_a_return_without_an_end_comes_once():
    first, last = sections(Wishes((letters((0, "A"), (30, "A")),)))
    assert times(first) == [] and times(last) == [30]


def test_a_first_time_that_lasts_nothing_does_not_come_back():
    """Two marks at one moment."""
    assert times(sections(Wishes((letters((0, "A"), (0, "B"), (30, "A")),), 60))[2]) == []


# --- marks come back with their section ---------------------------------------------------------------


def test_b_is_louder_each_time():
    """And A is as it was at first: as usual."""
    assert tells(SONG, loud(Mark(30, 3))) == [(30, 3), (60, None), (90, 3)]


def test_marks_inside_come_as_long_after_the_start():
    assert tells(SONG, loud(Mark(0, -6), Mark(45, 3))) == [(0, -6), (45, 3), (60, -6), (105, 3), (150, -6), (165, 3)]


def test_after_a_return_things_go_on_in_a_new_section():
    """C goes on as loud as the B before it."""
    row, k = unfolded(Wishes((SONG, loud(Mark(30, 3))), 180)).wishes.row("loudness"), 2
    assert row.before(130) == k and row.marks[k].value == 3


def test_what_a_section_is_like_after_a_return_comes_back_too():
    """B gets softer in the middle, its short return has not got there when A begins: so A is as usual, and is so when it returns."""
    assert tells(letters((0, "B"), (10, "B"), (15, "A"), (20, "A")), loud(Mark(5, -6)), 40) == [(5, -6), (10, None)]


def test_a_longer_return_has_them_again():
    assert tells(letters((0, "A"), (20, "B"), (40, "A")), loud(Mark(0, -3), Mark(10, 0), Mark(20, 3)), 75) == [
        (0, -3), (10, 0), (20, 3), (40, -3), (50, 0), (60, -3), (70, 0)]


def test_a_shorter_return_has_those_that_fit():
    assert tells(letters((0, "A"), (30, "B"), (60, "A"), (75, "C")), loud(Mark(0, -3), Mark(10, 0), Mark(20, 3)), 90) == [
        (0, -3), (10, 0), (20, 3), (60, -3), (70, 0)]


def test_a_change_just_as_a_shorter_return_ends_does_not_come():
    """Also where the numbers do not add up to the last digit, and the sum is a little less than it should be."""
    base, at, end = 24.016, 8.007, 32.023
    assert 0 < end - (base + at) < 1e-9
    assert tells(letters((0, "A"), (16.005, "B"), (base, "A"), (end, "C")), loud(Mark(0, 2), Mark(at, 0), Mark(16.005, -3)), 40) == [
        (0, 2), (8.01, 0), (16, -3), (round(base, 2), 2)]


def test_nothing_is_said_twice():
    """All as loud: one mark is enough."""
    assert tells(SONG, loud(Mark(0, -6))) == [(0, -6)]


def test_another_row_stays_as_it_is():
    wishes = Wishes((SONG, loud(Mark(30, 3)), Row("busy", (), "bass")), 180)
    assert unfolded(wishes).wishes.rows[0] is SONG and unfolded(wishes).wishes.row("busy", "bass").marks == ()
    assert unfolded(wishes).wishes.length == 180


# --- here only ----------------------------------------------------------------------------------------


def test_a_mark_in_a_return_holds_there_only():
    """The last B gets louder; not the ones before, and what B has comes in its place."""
    assert tells(SONG, loud(Mark(45, 3), Mark(160, 6))) == [(45, 3), (60, None), (105, 3), (150, None), (160, 6), (165, 3)]


def test_a_mark_in_a_return_ends_with_it():
    assert tells(SONG, loud(Mark(30, 3), Mark(100, 6))) == [(30, 3), (60, None), (90, 3), (100, 6), (120, 3)]


def test_here_only_in_the_first_time():
    """It ends where its section does, and does not come back."""
    assert tells(SONG, loud(Mark(0, -3), Mark(40, 6, here=True))) == [(0, -3), (40, 6), (60, -3)]


def test_here_only_before_anything_was_asked():
    assert tells(SONG, loud(Mark(40, 6, here=True))) == [(40, 6), (60, None)]


def test_here_only_outside_the_sections_says_nothing():
    row = Row("section", (Mark(0, "A"), Mark(20), Mark(40, "A")))
    assert tells(row, loud(Mark(30, 6, here=True)), 60) == [(30, 6), (40, None)]


@pytest.mark.parametrize("at, told", [(69.4, [60, 69.4]), (70.6, [60, 70.6]), (71.2, [60, 70, 71.2])])
def test_nothing_comes_back_right_beside_it(at, told):
    """Within a second there is only one mark, the one that is for there."""
    marks = tells(letters((0, "A"), (30, "B"), (60, "A")), loud(Mark(0, -3), Mark(10, 3), Mark(30, 0), Mark(at, 6, here=True)), 90)
    assert [t for t, *_ in marks if t >= 60] == told


def test_it_takes_the_place_of_one_that_comes_back_there():
    assert tells(SONG, loud(Mark(45, 3), Mark(105, 6))) == [(45, 3), (60, None), (105, 6), (120, 3), (150, None), (165, 3)]
    assert tells(SONG, loud(Mark(30, 3), Mark(90, 6))) == [(30, 3), (60, None), (90, 6), (120, 3)]


# --- glides -------------------------------------------------------------------------------------------


def test_a_glide_through_the_whole_walk_is_left_alone():
    marks = Mark(0, 100, glide=True), Mark(170, 120)
    assert written(SONG, Row("tempo", marks)) == marks


def test_a_glide_inside_comes_back():
    assert tells(SONG, loud(Mark(35, -6, glide=True), Mark(50, 3), Mark(60, 0))) == [
        (35, -6, "~"), (50, 3), (60, 0), (90, None), (95, -6, "~"), (110, 3), (150, None), (155, -6, "~"), (170, 3)]


def test_a_glide_to_the_next_section_arrives_in_the_returns_too():
    assert tells(SONG, loud(Mark(90 - 60, -6, glide=True), Mark(60, 3))) == [
        (30, -6, "~"), (60, 3), (90, -6, "~"), (120, 3), (150, -6, "~"), (180, 3)]


def test_a_glide_that_is_cut_short_gets_half_way():
    assert tells(letters((0, "A"), (30, "B"), (60, "A"), (70, "C")), loud(Mark(0, -6, glide=True), Mark(30, 0)), 90) == [
        (0, -6, "~"), (30, 0), (60, -6, "~"), (70, -4)]


def test_a_glide_across_a_border_is_shared_out():
    """From the start of A to the middle of B: each has its part of it."""
    row = Row("tempo", (Mark(0, 100, glide=True), Mark(45, 121)))
    assert tells(letters((0, "A"), (30, "B"), (60, "A"), (90, "B")), row, 120) == [
        (0, 100, "~"), (45, 121), (60, 100, "~"), (90, 113.55, "~"), (105, 121)]


def test_a_rise_right_before_the_same_again():
    """It arrives just before the next one begins from below."""
    marks = written(letters((0, "A"), (30, "B"), (60, "A"), (90, "A")), loud(Mark(0, -6, glide=True), Mark(30, 3)), 120)
    assert [(round(m.at, 1), m.value) for m in marks] == [(0, -6), (30, 3), (60, -6), (90, 3), (90, -6), (120, 3)] and marks[3].at < marks[4].at == 90


def test_here_only_in_a_glide_through_the_walk():
    """After its section the glide goes on from where it would be."""
    row = Row("tempo", (Mark(0, 100, glide=True), Mark(40, 140, here=True), Mark(180, 121)))
    assert tells(SONG, row) == [(0, 100, "~"), (40, 140), (60, 106.56, "~"), (180, 121)]


# --- where each comes from ----------------------------------------------------------------------------


def test_where_a_mark_comes_from():
    out = unfolded(Wishes((SONG, loud(Mark(0, -6), Mark(45, 3), Mark(160, 6))), 180))
    row = out.wishes.row("loudness")
    assert [out.origin(row, k) for k in range(len(row.marks))] == [
        (0, "own"), (1, "own"), (0, "copy"), (1, "copy"), (0, "set"), (2, "own"), (1, "copy")]


def test_free_again_comes_from_no_mark():
    out = unfolded(Wishes((SONG, loud(Mark(30, 3))), 180))
    assert out.origin(out.wishes.row("loudness"), 1) == (-1, "set")


def test_a_key_by_steps_comes_back_as_it_was():
    """A in C, B two semitones up: B is in D each time, though the last one comes after C, which is in F."""
    key = Row("key", (Mark(0, 0), Mark(30, 2, step=True), Mark(60, 0), Mark(120, 5)))
    out = unfolded(Wishes((SONG, key), 180))
    row = out.wishes.row("key")
    said = {m.at: out.key(row, k, lambda k: 9) for k, m in enumerate(row.marks)}
    assert said == {0: 0, 30: 2, 60: 0, 90: 2, 120: 5, 150: 2}


def test_a_key_by_steps_from_what_was_played():
    """Nothing was asked for before: it counts from the key in which the walk was the first time."""
    out = unfolded(Wishes((SONG, Row("key", (Mark(30, 2, step=True),))), 180))
    row = out.wishes.row("key")
    assert [out.key(row, k, {0: 7}.get) for k in range(len(row.marks))] == [9, None, 9]


def test_a_round_says_again_where_it_begins_in_a_return():
    """Though the same holds there already: it goes on where it did in the first time, not where it has got to. Outside of returns nothing is said twice."""
    out = unfolded(Wishes((SONG, Row("chords", (Mark(10, "C F"),)), loud(Mark(10, 3))), 180))
    row = out.wishes.row("chords")
    assert [(m.at, m.value, *out.origin(row, k)) for k, m in enumerate(row.marks)] == [
        (10, "C F", 0, "own"), (60, None, -1, "set"), (70, "C F", 0, "copy"), (90, "C F", 0, "set"), (150, "C F", 0, "set")]
    assert [m.at for m in out.wishes.row("loudness").marks] == [10, 60, 70]


# --- on which beat ------------------------------------------------------------------------------------


def test_a_return_is_as_long_as_the_first_time_to_the_beat():
    """The first A lasts 61 beats; so does the second, wherever its own end would be."""
    ties = unfolded(Wishes((letters((0, "A"), (30, "B"), (60, "A"), (90, "C")), loud(Mark(12, 3))), 120)).ties
    fell = {0: 0, 30: 61, 60: 118, 12: 25}
    assert falls(90, fell, ties, lambda t: pytest.fail("rounded")) == 179
    assert falls(72, fell, ties, lambda t: pytest.fail("rounded")) == 143


def test_a_moment_of_its_own():
    assert falls(33.3, {}, {}, lambda t: round(2 * t)) == 67 and falls(33.3, {33.3: 66}, {}, round) == 66


@pytest.mark.parametrize("end, tied", [(90, True), (91, True), (89, True), (92, False), (80, False), (120, True)])
def test_only_a_return_that_is_about_as_long_is_tied(end, tied):
    """One of twice the length begins twice, and is tied too."""
    assert (end in unfolded(Wishes((letters((0, "A"), (30, "B"), (60, "A"), (end, "C")),), 150)).ties) is tied


def test_many_short_ones_do_not_drift():
    """Six seconds that come again and again: each second time where the clock says. Of twenty, the third."""
    assert sorted(unfolded(Wishes((letters((0, "A"), (6, "A")),), 30)).ties) == [12, 24]
    assert sorted(unfolded(Wishes((letters((0, "A"), (20, "A")),), 120)).ties) == [40, 60, 100, 120]


def test_something_new_is_not_tied():
    """It has no pieces that would have to be as long."""
    wishes = Wishes((letters((0, "A"), (30, "B"), (60, "A"), (90, "C")), loud(Mark(12, 3))), 120)
    assert set(unfolded(wishes).ties) == {72, 90} and unfolded(dataclasses.replace(wishes, back="new")).ties == {}


def test_a_tempo_inside_is_no_other_tempo():
    """Wherever it lies: that 70.3 − 60 is not quite 10.3 says nothing."""
    form = letters((0, "A"), (30, "B"), (60, "A"), (90, "C"))
    assert not [t for t in range(1, 300) if set(unfolded(Wishes((form, Row("tempo", (Mark(0, 100), Mark(t / 10, 131), Mark(30, 90)))), 120)).ties) < {90}]


@pytest.mark.parametrize("marks, tied", [
    ((Mark(0, 100),), True), ((Mark(10, 100),), True), ((Mark(30, 120),), True), ((Mark(0, 100), Mark(60, 100.5)), True), ((), True), ((Mark(0, 100), Mark(30, 120), Mark(90, 80)), True), ((Mark(20, 100, glide=True), Mark(28, 120)), True),
    ((Mark(0, 100), Mark(60, 102)), False), ((Mark(70, 100),), False), ((Mark(0, 100, glide=True), Mark(30, 120), Mark(60, 100, glide=True), Mark(90, 130)), False), ((Mark(0, 100), Mark(70, 120)), False), ((Mark(0, 100), Mark(85, 120)), False), ((Mark(0, 100, glide=True), Mark(100, 120)), False)],
    ids=["one tempo", "from inside the first", "another in between", "nearly the same", "none asked for", "others after it", "it gets faster each time", "a little faster", "asked for in the return", "it rises further",
         "another in the return", "another near its end", "faster all along"])
def test_at_another_tempo_it_is_as_long_in_seconds(marks, tied):
    """As many beats would last longer, or less."""
    form = letters((0, "A"), (30, "B"), (60, "A"), (90, "C"))
    assert (90 in unfolded(Wishes((form, Row("tempo", marks)), 120)).ties) is tied


def test_a_border_that_was_given_its_beat_stays_there():
    ties = unfolded(Wishes((letters((0, "A"), (30, "B"), (60, "A"), (90, "C")),), 120)).ties
    assert falls(90, {90: 170}, ties, round) == 170


def test_a_rise_arrives_on_the_beat_where_the_next_begins():
    out = unfolded(Wishes((letters((0, "A"), (30, "B"), (60, "A"), (90, "A")), loud(Mark(0, -6, glide=True), Mark(30, 3))), 120))
    before, at = [m.at for m in out.wishes.row("loudness").marks if 89 < m.at < 91]
    beat = {0: 0, 30: 61, 60: 118}
    assert falls(before, beat, out.ties, round) == falls(at, beat, out.ties, round) == 179


def test_a_rise_arrives_though_something_else_begins_there():
    """As high as the first time; the next mark is not what it glides to."""
    marks = tells(letters((0, "A"), (30, "B"), (60, "A"), (90, "C")), loud(Mark(0, -6, glide=True), Mark(30, 3), Mark(90, -3)), 120)
    assert marks == [(0, -6, "~"), (30, 3), (60, -6, "~"), (90, 3), (90, -3)]


def test_here_only_until_the_walk_ends():
    """There is nothing to go back to."""
    row = loud(Mark(0, 3), Mark(160, -6, here=True))
    assert tells(SONG, row) == [(0, 3), (160, -6)]
    assert tells(letters((0, "A"), (30, "B"), (150, "A"), (170, None)), row) == [(0, 3), (160, -6), (170, 3)]

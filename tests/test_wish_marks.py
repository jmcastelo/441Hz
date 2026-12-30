"""What a hand does to a mark that is seen in several places, as its section comes back (`hz441.wish_marks`)."""

import pytest

from hz441.sections import unfolded
from hz441.wish_marks import Place, letters, put, snapped
from hz441.wishes import LETTERS, Mark, Row, Wishes

FORM = Row("section", (Mark(0, "A"), Mark(30, "B"), Mark(60, "A"), Mark(90, "C"), Mark(130, "A")))      # the last one longer by 20 s


def song(*marks, what="loudness", lane="", form=FORM, length=180):
    return Wishes((form, Row(what, marks, lane)), length)


def place(wishes, k, shift=0.0, what="loudness", lane=""):
    return Place(wishes, what, lane, k, shift)


def there(found, what="loudness", lane="") -> list:
    """(s, value) of the marks as they are written, those here only with a !."""
    wishes = found if isinstance(found, Wishes) else found.wishes
    return [(m.at, m.value, *("!" * m.here)) for m in wishes.row(what, lane).marks]


# --- a new one -------------------------------------------------------------------------------------------


def test_a_new_mark_in_a_first_time():
    found = put(song(), "loudness", "", 12, 3.0)
    assert there(found) == [(12, 3)] and (found.k, found.shift, found.at) == (0, 0, 12)


def test_a_new_mark_in_a_return_is_for_all_of_them():
    """It is written into the first time, and seen where it was put."""
    found = put(song(Mark(5, -3.0)), "loudness", "", 72, 3.0)
    assert there(found) == [(5, -3), (12, 3)] and (found.k, found.shift, found.at) == (1, 60, 72)
    assert [m.at for m in unfolded(found.wishes).wishes.row("loudness").marks if m.value == 3] == [12, 72, 142, 172]


def test_a_new_mark_at_the_start_of_a_return():
    found = put(song(), "loudness", "", 60, 3.0)
    assert there(found) == [(0, 3)] and found.at == 60


def test_a_new_mark_where_a_longer_return_begins_anew():
    found = put(song(), "loudness", "", 170, 3.0)
    assert there(found) == [(10, 3)] and (found.shift, found.at) == (160, 170)


def test_a_new_mark_past_the_first_time():
    """In a walk without an end the last return comes once: what lies past its first time's length has no place in that."""
    wishes = song(form=Row("section", (Mark(0, "A"), Mark(30, "A"))), length=None)
    assert put(wishes, "loudness", "", 50, 3.0).shift == 30 and there(put(wishes, "loudness", "", 70, 3.0)) == [(70, 3)]


def test_a_new_mark_stays_in_the_first_time():
    """However near its end one puts it, or its neighbours are."""
    assert there(put(song(), "loudness", "", 89.8, 3.0)) == [(29, 3)]
    assert there(put(song(Mark(29, 0.0)), "loudness", "", 89.8, 3.0))[-1] == (30, 3)


def test_a_new_mark_within_a_glide_goes_on_gliding():
    wishes = song(Mark(2, 0.0, glide=True), Mark(20, 6.0))
    assert put(wishes, "loudness", "", 70, 3.0).mark == Mark(10, 3.0, glide=True)
    assert put(wishes, "loudness", "", 85, 3.0).mark == Mark(25, 3.0)


def test_a_new_section_is_where_it_is_put():
    found = put(song(), "section", "", 75, "D")
    assert found.at == 75 and found.wishes.row("section").marks[3] == Mark(75, "D")


def test_without_sections():
    wishes = Wishes((Row("tempo", (Mark(10, 90.0),)),), 60)
    found = put(wishes, "tempo", "", 10.4, 100.0)
    assert there(found, "tempo") == [(10, 90), (11, 100)] and found.others == () and not found.only and found.section is None


def test_no_place_without_its_row():
    with pytest.raises(ValueError, match="no row 'tempo'"):
        _ = Place(song(), "tempo", "", 0).mark


# --- moved ------------------------------------------------------------------------------------------------


def test_one_that_comes_back_moves_all_of_them():
    found = place(song(Mark(12, 3.0)), 0, 60).moved(80)
    assert there(found) == [(20, 3)] and found.at == 80


@pytest.mark.parametrize("t, at", [(20, 0), (200, 29), (88, 28)])
def test_one_that_comes_back_does_not_leave_its_section(t, at):
    """Or it would be gone from under the hand; the one in the first time can."""
    assert there(place(song(Mark(12, 3.0)), 0, 60).moved(t)) == [(at, 3)]
    assert place(song(Mark(12, 3.0)), 0).moved(45).at == 45


def test_a_mark_moves_between_its_neighbours():
    wishes = song(Mark(5, 0.0), Mark(12, 3.0), Mark(20, 0.0))
    assert place(wishes, 1).moved(2).at == 6 and place(wishes, 1, 60).moved(99).at == 79


def test_the_start_of_a_section_takes_along_what_stands_there():
    """In every row, but no mark a little beside it, nor past another."""
    wishes = song(Mark(30, 3.0), Mark(31.5, 0.0)).put(Row("who", (Mark(0, "bass"), Mark(30, "")), "bass")).put(Row("busy", (Mark(29, 0.5),), "bass"))
    found = place(wishes, 1, what="section").moved(40)
    assert found.at == 40 and [m.at for m in found.wishes.row("who", "bass").marks] == [0, 40]
    assert there(found) == [(30.5, 3), (31.5, 0)] and there(found, "busy", "bass") == [(29, 0.5)]
    assert [m.at for m in place(wishes, 1, what="section").moved(200).wishes.row("section").marks] == [0, 59, 60, 90, 130]


# --- a value, and none ----------------------------------------------------------------------------------------


def test_another_value():
    """It stays where it is."""
    found = place(song(Mark(12, 3.0)), 0, 60).replaced(Mark(99, -6.0, glide=True))
    assert found.mark == Mark(12, -6.0, glide=True) and found.at == 72


def test_taken_away():
    assert there(place(song(Mark(5, 0.0), Mark(12, 3.0)), 1, 60).removed()) == [(5, 0)]


@pytest.mark.parametrize("value, says", [(3.0, True), (0.0, False)])
def test_whether_a_mark_says_anything(value, says):
    """Judged by what it means, returns and all."""
    assert put(song(Mark(5, 0.0)), "loudness", "", 72, value).says == says


def test_what_a_return_says_already():
    """In the row as it is written, the last mark is news after the one before; but the return in between has said the same."""
    wishes = song(Mark(0, -6.0), Mark(30, 0.0), Mark(95, -6.0))
    assert not place(wishes, 2).says and place(wishes, 1).says and place(wishes, 1, what="section").says


# --- here only -----------------------------------------------------------------------------------------------


def test_the_others_of_a_section():
    wishes = song(Mark(12, 3.0), Mark(40, 0.0))
    assert [one.start for one in place(wishes, 0).others] == [60, 130] and [one.start for one in place(wishes, 0, 60).others] == [0, 130]
    assert place(wishes, 1).others == place(wishes, 0, what="section").others == ()


def test_here_only_in_the_first_time():
    found = place(song(Mark(12, 3.0)), 0).alone(True)
    assert there(found) == [(12, 3, "!")] and found.only and found.at == 12
    back = found.alone(False)
    assert there(back) == [(12, 3)] and not back.only


def test_here_only_in_a_return():
    """The others stay, unless it was put there just now."""
    one = place(song(Mark(12, 3.0)), 0, 60)
    assert not one.only
    found = one.alone(True)
    assert there(found) == [(12, 3), (72, 3, "!")] and (found.k, found.shift, found.at) == (1, 0, 72) and found.only
    assert there(one.alone(True, new=True)) == [(72, 3, "!")]


def test_each_time_again():
    """What was here only is for all of them, in the place of the one it was made from, if that is still there."""
    found = place(song(Mark(12, 3.0)), 0, 60).alone(True).replaced(Mark(0, -6.0, here=True)).alone(False)
    assert there(found) == [(12, -6)] and (found.k, found.shift, found.at) == (0, 60, 72) and not found.only
    moved = place(song(Mark(12, 3.0), Mark(78, -6.0, here=True)), 1).alone(False)
    assert there(moved) == [(12, 3), (18, -6)] and moved.at == 78


def test_a_mark_written_in_a_return_holds_there_only():
    """Whatever it says of itself: the sections may have been put later."""
    one = place(song(Mark(72, 3.0)), 0)
    assert one.only and there(one.alone(False)) == [(12, 3)] and one.alone(False).at == 72


def test_a_glide_from_another_section_ends_where_it_ends():
    """It belongs to the whole walk: a mark in a return that is no longer for there only stays, if it is where a glide arrives."""
    one = place(song(Mark(40, 0.0, glide=True), Mark(72, 3.0, here=True)), 1)
    assert one.only and there(one.alone(False)) == [(40, 0), (72, 3)] and not one.alone(False).only


def test_what_does_not_come_back_is_never_here_only():
    assert not place(song(Mark(40, 3.0)), 0).only and not Place(song(), "section", "", 0).only


# --- what a hand means ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("t, to", [(31.4, 30), (28.7, 30), (45.4, 45), (45.6, 46), (131, 130), (179.3, 180)])
def test_a_border_is_meant(t, to):
    """By a hand that is near one; else a whole second."""
    assert snapped(song(), "loudness", t, 1.5) == to


def test_the_border_exactly():
    """In a walk of another length the sections do not begin on whole seconds."""
    wishes = song().over(100)
    start = wishes.row("section").marks[1].at
    assert start != round(start) and snapped(wishes, "tempo", 17, 1.0) == start and snapped(wishes, "tempo", 19, 1.0) == 19


@pytest.mark.parametrize("k, t, to", [(3, 91, 90), (3, 93.2, 93), (4, 121, 121), (1, 48.8, 50), (None, 158.6, 160), (None, 118.6, 119)])
def test_as_long_as_the_other_time(k, t, to):
    """The end of a section is near where it would be as long as it is elsewhere: B 30 s, A 30 or 50 s, C there is but one."""
    assert snapped(song(), "section", t, 1.5, k) == to


def test_the_same_section_twice():
    """How long the second one is changes with the border between them: it is no measure."""
    wishes = song(form=Row("section", (Mark(0, "A"), Mark(30, "A"), Mark(70, "B"))))
    assert snapped(wishes, "section", 39, 2, 1) == 39 and snapped(wishes, "section", 61, 2, 2) == 60


def test_no_measure_without_an_end():
    assert snapped(Wishes((Row("section", (Mark(0, "A"), Mark(30, "A"))),)), "section", 29.2, 2, 1) == 29 == snapped(Wishes(), "tempo", 29.2, 2)


# --- letters ------------------------------------------------------------------------------------------------------


def test_the_letters_that_a_section_can_have():
    """Those that the others have, and the next one."""
    wishes = song()
    assert letters(wishes, 3) == (["A", "B"], "C") and letters(wishes, 1) == (["A", "C"], "B") and letters(wishes, 0) == (["B", "A", "C"], "D")
    assert letters(Wishes(), 0) == ([], "A")
    assert letters(Wishes((Row("section", tuple(Mark(9 * k, letter) for k, letter in enumerate(LETTERS))),)), 26)[1] is None

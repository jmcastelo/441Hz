"""What one wishes of a mixed walk (`hz441.wishes`): rows, marks, and what they say at a moment."""

import json

import pytest

from hz441.wishes import Mark, Row, Wishes, from_data


def tempo(*marks):
    return Row("tempo", tuple(marks))


# --- what a mark says ---------------------------------------------------------------------------------


def test_a_mark_holds_until_the_next():
    row = Row("busy", (Mark(10, 0.2), Mark(20, 0.8)), "bass")
    assert [row.before(t) for t in (0, 9.9, 10, 19.9, 20, 500)] == [-1, -1, 0, 0, 1, 1]
    assert row.number(0, 15) == 0.2 and row.number(1, 500) == 0.8


def test_marks_are_put_in_their_order():
    assert [mark.at for mark in tempo(Mark(30, 90), Mark(0, 120)).marks] == [0, 30]


def test_a_number_glides():
    row = Row("loudness", (Mark(10, -10, glide=True), Mark(20, 0)))
    assert [row.number(0, t) for t in (0, 10, 15, 20, 99)] == [-10, -10, -5, 0, 0]


def test_a_tempo_glides_by_equal_shares():
    row = tempo(Mark(0, 80, glide=True), Mark(10, 125))
    assert row.number(0, 5) == pytest.approx(100)


@pytest.mark.parametrize("after", [(), (Mark(20),), (Mark(20), Mark(30, 90))], ids=["the last", "before a free one", "and one after it"])
def test_nothing_to_glide_to(after):
    row = tempo(Mark(0, 80, glide=True), *after)
    assert not row.glides(0) and row.number(0, 15) == 80


def test_a_free_mark_says_nothing():
    row = tempo(Mark(0, 80), Mark(5))
    assert row.number(1) is None and Row("who", (Mark(0),), "bass").names(0) == ()


def test_names():
    assert Row("who", (Mark(0, "piano,organ"), Mark(1, "")), "rest").names(0) == ("piano", "organ")


# --- where something changes at once ------------------------------------------------------------------


@pytest.mark.parametrize("marks, jumps", [
    ((Mark(0, 80), Mark(9, 90)), [True, True]),
    ((Mark(0, 80), Mark(9, 80)), [True, False]),                    # the same again
    ((Mark(0, 80, glide=True), Mark(9, 90)), [True, False]),        # it arrives there
    ((Mark(0, 80, glide=True), Mark(9)), [True, True]),             # it had nowhere to glide to
    ((Mark(0), Mark(9, 80)), [False, True]),                        # free, as before it
], ids=["jump", "same", "arrives", "free", "from free"])
def test_jumps(marks, jumps):
    assert [tempo(*marks).jumps(k) for k in range(2)] == jumps


def test_steps_always_change_the_key():
    """Two semitones up, and another two. But a free mark is a free mark."""
    assert Row("key", (Mark(0, 2, step=True), Mark(9, 2, step=True))).jumps(1) and not Row("key", (Mark(0, step=True),)).jumps(0)


def test_as_loud_as_usual_is_no_change():
    """To begin a glide there cuts nothing."""
    row = Row("loudness", (Mark(0, 0, glide=True), Mark(9, -5), Mark(12, 0), Mark(15), Mark(20, -5)))
    assert [row.jumps(k) for k in range(5)] == [False, False, True, False, True]


def test_a_harmony_brought_along_is_a_change():
    row = Row("who", (Mark(0, "piano"), Mark(9, "piano", along=True)), "voice")
    assert row.jumps(1)


# --- what cannot be -----------------------------------------------------------------------------------


@pytest.mark.parametrize("what, lane, mark, words", [
    ("volume", "", Mark(0, 1), "no wish 'volume'"),
    ("busy", "", Mark(0, 0.5), "the walk"),
    ("key", "bass", Mark(0, 1), "bass"),
    ("tempo", "", Mark(-1, 100), "-1"),
    ("tempo", "", Mark(float("nan"), 100), "nan"),
    ("tempo", "", Mark(0, 39), "39"),
    ("tempo", "", Mark(0, "fast"), "fast"),
    ("loudness", "", Mark(0, 6.5), "6.5"),
    ("key", "", Mark(0, 12), "12"),
    ("key", "", Mark(0, 1.5), "1.5"),
    ("key", "", Mark(0, -12, step=True), "-12"),
    ("key", "", Mark(0, 1, glide=True), "glide"),
    ("tempo", "", Mark(0, 100, step=True), "steps"),
    ("who", "rest", Mark(0, 3), "3"),
    ("who", "rest", Mark(0, "piano", along=True), "along"),
])
def test_what_cannot_be(what, lane, mark, words):
    with pytest.raises(ValueError, match=words):
        Row(what, (mark,), lane)


@pytest.mark.parametrize("mark", [Mark(0, -11, step=True), Mark(0, 0), Mark(0, 11)])
def test_keys_that_can_be(mark):
    assert Row("key", (mark,)).number(0) == mark.value


def test_one_row_for_a_wish():
    with pytest.raises(ValueError, match="two rows"):
        Wishes((tempo(), tempo()))


@pytest.mark.parametrize("follow", [-0.1, 1.1])
def test_how_much_they_count(follow):
    with pytest.raises(ValueError, match="followed"):
        Wishes(follow=follow)


# --- all of them --------------------------------------------------------------------------------------


def test_rows_may_come_in_any_way():
    assert Wishes([tempo(Mark(0, 100))]) == Wishes((tempo(Mark(0, 100)),)) and hash(Wishes([tempo()])) == hash(Wishes((tempo(),)))


def test_none_without_a_mark():
    assert not Wishes() and not Wishes((tempo(),)) and Wishes((tempo(Mark(0, 100)),))


def test_marks_keep_their_share_of_another_length():
    wishes = Wishes((tempo(Mark(30, 100, glide=True), Mark(60, 90)),), length=120)
    longer = wishes.over(240)
    assert longer.length == 240 and longer.rows[0].marks == (Mark(60, 100, glide=True), Mark(120, 90))
    assert wishes.over(120) == wishes == longer.over(120)


@pytest.mark.parametrize("own, walks, length", [(None, 90, 90), (90, None, 90), (None, None, None)])
def test_marks_stay_where_a_length_is_not_known(own, walks, length):
    row = tempo(Mark(30, 100))
    assert Wishes((row,), own).over(walks) == Wishes((row,), length)


@pytest.mark.parametrize("what, value, louder", [("loudness", 1, True), ("loudness", 0, False), ("loudness", None, False), ("tempo", 100, False)])
def test_louder_than_usual(what, value, louder):
    assert Wishes((Row(what, (Mark(0, value),)),)).louder is louder


EVERYTHING = Wishes((Row("key", (Mark(0, 3), Mark(9, -2, step=True))), tempo(Mark(0, 90.5, glide=True), Mark(60, 120), Mark(80)),
                     Row("loudness", (Mark(3, -10),), "drums"), Row("busy", (Mark(5, 0.25),), "bass"),
                     Row("who", (Mark(0, ""), Mark(20, "piano,organ", along=True)), "voice")), 90.0, 0.7)


def test_written_and_read_again():
    assert from_data(json.loads(json.dumps(EVERYTHING.to_data()))) == EVERYTHING
    assert from_data(None) == from_data({}) == Wishes()


def test_what_a_later_version_added_is_left_out():
    data = EVERYTHING.to_data()
    data["rows"].append({"what": "mood", "marks": []})
    data["rows"][0]["marks"][0]["colour"] = "red"
    assert from_data(data) == EVERYTHING


def test_what_cannot_be_is_not_read():
    data = EVERYTHING.to_data()
    data["rows"][1]["marks"][0]["value"] = 1000
    with pytest.raises(ValueError, match="1000"):
        from_data(data)

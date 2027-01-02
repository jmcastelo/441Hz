"""What one wishes of a mixed walk (`hz441.wishes`): rows, marks, and what they say at a moment."""

import json

import pytest

from hz441.lanes import ADDED
from hz441.wishes import Like, Mark, Row, Wishes, can_be_wished, differences, from_data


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


def test_the_same_section_again_is_a_change():
    row = Row("section", (Mark(0, "A"), Mark(9, "A"), Mark(20), Mark(30)))
    assert [row.jumps(k) for k in range(4)] == [True, True, True, False]


def test_the_same_round_again_is_a_change():
    """It begins anew."""
    row = Row("chords", (Mark(0, "C F"), Mark(9, "C F"), Mark(20), Mark(30)))
    assert [row.jumps(k) for k in range(4)] == [True, True, True, False]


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
    ("section", "", Mark(0, "É"), "letter"),
    ("section", "", Mark(0, 1), "letter"),
    ("section", "", Mark(0, "AB"), "letter"),
    ("chords", "", Mark(0, "C hm"), "“hm” is no chord"),
    ("chords", "", Mark(0, ""), "no chord is written"),
    ("chords", "", Mark(0, 5), "“5” is no chord"),
    ("chords", "rest", Mark(0, "C"), "rest"),
    ("section", "", Mark(0, "A", here=True), "here only"),
    ("section", "bass", Mark(0, "A"), "bass"),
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


def test_how_a_section_comes_back():
    with pytest.raises(ValueError, match="again"):
        Wishes(back="again")
    assert Wishes().back == "variation"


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


def test_marks_stay_beside_a_song_that_plays_itself():
    """They belong to its moments: also those that a shorter walk does not get to, which are there again in a longer one."""
    row = tempo(Mark(30, 100), Mark(60, 90))
    wishes = Wishes((row,), length=120, like=Like(7, 0.0, ("voice",)))
    assert wishes.over(40).rows == wishes.over(240).rows == (row,) and wishes.over(40).length == 40
    assert wishes.over(40).over(120) == wishes
    assert Wishes((row,), length=120, like=Like(7)).over(60).rows == (tempo(Mark(15, 100), Mark(30, 90)),)         # (others play all of it)


@pytest.mark.parametrize("keep, deaf", [
    ((), set()), (("voice",), {("tempo", ""), ("busy", "voice")}), (("drums", "bass"), {("tempo", ""), ("busy", "drums"), ("busy", "bass")}),
    (("rest",), {("tempo", ""), ("key", ""), ("chords", ""), ("busy", "rest")})])
def test_what_a_song_that_plays_itself_does_not_heed(keep, deaf):
    wishes = Wishes(like=Like(7, 0.0, keep))
    assert {one for one in can_be_wished() if not wishes.heeds(*one)} == deaf and all(Wishes().heeds(*one) for one in can_be_wished())


@pytest.mark.parametrize("own, walks, length", [(None, 90, 90), (90, None, 90), (None, None, None)])
def test_marks_stay_where_a_length_is_not_known(own, walks, length):
    row = tempo(Mark(30, 100))
    assert Wishes((row,), own).over(walks) == Wishes((row,), length)


@pytest.mark.parametrize("what, value, louder", [("loudness", 1, True), ("loudness", 0, False), ("loudness", None, False), ("tempo", 100, False)])
def test_louder_than_usual(what, value, louder):
    assert Wishes((Row(what, (Mark(0, value),)),)).louder is louder


EVERYTHING = Wishes((Row("section", (Mark(0, "A"), Mark(50, "B"))), Row("key", (Mark(0, 3), Mark(9, -2, step=True))),
                     Row("chords", (Mark(4, "C | Am F"), Mark(9))), tempo(Mark(0, 90.5, glide=True), Mark(60, 120), Mark(80)),
                     Row("loudness", (Mark(3, -10, here=True),), "drums"), Row("busy", (Mark(5, 0.25),), "bass"),
                     Row("who", (Mark(0, ""), Mark(20, "piano,organ", along=True)), "voice")), 90.0, 0.7, "relative")


def test_written_and_read_again():
    assert from_data(json.loads(json.dumps(EVERYTHING.to_data()))) == EVERYTHING
    assert from_data(None) == from_data({}) == Wishes()


def test_what_a_later_version_added_is_left_out():
    data = EVERYTHING.to_data()
    data["rows"].append({"what": "mood", "marks": []})
    data["rows"][0]["marks"][0]["colour"] = "red"
    assert from_data(data) == EVERYTHING


def test_what_an_earlier_version_did_not_know():
    data = EVERYTHING.to_data()
    del data["back"], data["follow"], data["length"]
    assert from_data(data) == Wishes(EVERYTHING.rows)


def test_what_cannot_be_is_not_read():
    data = EVERYTHING.to_data()
    data["rows"][3]["marks"][0]["value"] = 1000
    with pytest.raises(ValueError, match="1000"):
        from_data(data)


# --- rows and marks put in, changed and taken out -----------------------------------------------------


def test_rows_have_their_order():
    """Those of the whole walk first, then lane by lane, however they came."""
    w = Wishes()
    for what, lane in (("busy", "voice"), ("who", "voice"), ("loudness", "drums"), ("loudness", ""), ("section", ""), ("chords", ""), ("key", "")):
        w = w.put(Row(what, (Mark(1),), lane))
    assert [(row.what, row.lane) for row in w.rows] == [
        ("section", ""), ("key", ""), ("chords", ""), ("loudness", ""), ("loudness", "drums"), ("who", "voice"), ("busy", "voice")]
    assert len(can_be_wished()) == len(set(can_be_wished())) == 5 + (4 + len(ADDED)) * 3
    assert can_be_wished(("bass", "fifth")) == [row for row in can_be_wished() if row[1] in ("", "bass", "fifth")]


def test_one_row_in_the_place_of_another():
    w = Wishes((tempo(Mark(0, 100)), Row("key", (Mark(5, 3),))), 60, 0.8)
    other = w.put(tempo(Mark(9, 120)))
    assert [row.what for row in other.rows] == ["key", "tempo"] and other.row("tempo").marks == (Mark(9, 120),)
    assert (other.length, other.follow) == (60, 0.8) and w.row("tempo").marks == (Mark(0, 100),)
    assert other.without("tempo").rows == (Row("key", (Mark(5, 3),)),) and other.row("busy", "bass") is None


def test_one_mark_in_the_place_of_another():
    row = tempo(Mark(0, 100), Mark(9, 120), Mark(20, 90))
    assert row.replaced(1, Mark(30, 80)).marks == (Mark(0, 100), Mark(20, 90), Mark(30, 80))        # (in their order)
    assert row.replaced(0, None).marks == row.marks[1:] and row.replaced(2, None).marks == row.marks[:2]


# --- where two versions part --------------------------------------------------------------------------


A, B, C = Mark(10, 100), Mark(20, 120), Mark(30, 90)


@pytest.mark.parametrize("old, new, at", [
    ((A, B, C), (A, B, C), None),
    ((A, B, C), (A, Mark(20, 121), C), (20,)),
    ((A, B, C), (A, Mark(17, 120), C), (17, 20)),                   # moved: where it was, and where it is
    ((A, B, C), (A, C), (20, 30)),                                  # taken out: from there on; the next one is another, too
    ((A, B), (A, B, C), (30,)),
    ((), (A,), (10,)),
    ((A,), (), (10,)),
    ((), (Mark(5),), None),                                         # free where nothing was asked
    ((A,), (A, Mark(15, 100)), None),                               # the same again
    ((A, B), (Mark(10, 100, glide=True), B), (10,)),
    ((Mark(10, 100, glide=True), B), (Mark(10, 100, glide=True), Mark(20, 130)), (10,)),        # another to glide to: from where it begins
    ((Mark(10, 100, glide=True),), (A,), None),                     # nothing to glide to
    ((Mark(10, 100, glide=True), B), (Mark(10, 100, glide=True),), (10,)),
], ids=["same", "value", "moved", "out", "one more", "first", "last", "free", "nothing new", "glide", "end of a glide", "no glide", "glide cut"])
def test_where_two_versions_part(old, new, at):
    found = list(differences(Wishes((tempo(*old),)), Wishes((tempo(*new),))))
    assert found == ([] if at is None else [("tempo", "", at)])


def test_as_usual_and_free_are_as_loud():
    a, b = (Wishes((Row("loudness", (Mark(0, -3), Mark(9, value))),)) for value in (0, None))
    assert not list(differences(a, b)) and list(differences(a, Wishes())) == [("loudness", "", (0,))]


def test_free_is_not_as_calm_as_can_be():
    """A loudness that is free is as usual, 0 dB; but how busy a lane is has no usual."""
    a, b = (Wishes((Row("busy", (Mark(0, 0.5), Mark(9, value)), "bass"),)) for value in (None, 0.0))
    assert list(differences(a, b)) == [("busy", "bass", (9,))]


def test_each_row_for_itself():
    a = Wishes((Row("busy", (Mark(3, 1),), "bass"), Row("who", (Mark(5, ""),), "drums")))
    b = a.put(Row("busy", (Mark(3, 0),), "bass")).put(Row("busy", (Mark(8, 0),), "drums"))
    assert list(differences(a, b)) == [("busy", "drums", (8,)), ("busy", "bass", (3,))]


def test_how_much_they_count_changes_all_of_them():
    a = Wishes((tempo(Mark(4, 100), Mark(9, 90)), Row("busy", (), "bass")))
    assert list(differences(a, Wishes(a.rows, follow=1))) == [("tempo", "", (4,))]


def sections(*letters, back="variation"):
    return Wishes((Row("section", tuple(Mark(10 * k, letter or None) for k, letter in enumerate(letters))),), 100, back=back)


@pytest.mark.parametrize("old, new, at", [
    ("ABA", "BAB", None),                                           # other names for the same
    ("", "A", None),                                                # one section, from the start: nothing comes back
    ("", "AB", (10,)),
    ("ABA", "ABB", (20,)),
    ("ABCA", "ABCB", (30,)),
    ("ABC", "AB", (20,)),
    ("AB", "A-", (10,)),
], ids=["names", "one", "two", "after itself", "another", "one more", "none"])
def test_where_the_sections_part(old, new, at):
    a, b = (sections(*("" if letter == "-" else letter for letter in letters)) for letters in (old, new))
    assert list(differences(a, b)) == ([] if at is None else [("section", "", at)])


def test_another_way_to_come_back_is_a_change_from_the_first_return_on():
    a, b = sections(*"ABAB"), sections(*"ABAB", back="same")
    assert list(differences(a, b)) == [("section", "", (20,))] and not list(differences(sections(*"AB"), sections(*"AB", back="same")))


def test_how_much_they_count_does_not_concern_the_sections():
    a = sections(*"ABA")
    assert not list(differences(a, Wishes(a.rows, a.length, 1)))


def test_here_only_is_told_by_what_is_written_out():
    a, b = (Wishes((tempo(Mark(10, 100, here=here)),)) for here in (True, False))
    assert not list(differences(a, b))


# --- keys by steps, and the room of a mark ---------------------------------------------------------


def test_the_key_of_a_mark():
    """By name, or by steps from the mark before; from what was played, if that asks for none, or there is none."""
    row = Row("key", (Mark(0, 7, step=True), Mark(10, 9), Mark(20, 7, step=True), Mark(30, -2, step=True), Mark(40), Mark(50, 1, step=True)))
    played = {0: 0, 5: 11}
    assert [row.key(k, played.get) for k in range(6)] == [7, 9, 4, 2, None, 0]
    assert Row("key", (Mark(0, 7, step=True), Mark(9, 2, step=True))).key(1, lambda k: None) is None        # (nothing played yet)


def test_the_room_of_a_mark():
    """A second from its neighbours and from the end; between two that leave no room, in their middle."""
    row = Row("tempo", (Mark(0, 100), Mark(30, 110), Mark(31, 120)))
    assert row.room(-1, 1) == (0, 29) and row.room(1, 3, 60) == (31, 59) and row.room(1, 3) == (31, float("inf"))
    assert row.room(0, 2) == (1, 30) and row.room(1, 2) == (30.5, 30.5) and row.room(2, 3, 20) == (32, 32)
    assert row.room(0, 1, 20) == (1, 19) and row.room(0, 1, 29.5) == (1, 28.5) and row.room(0, 1, 40) == (1, 29)       # (the next beyond the end)


def test_who_plays_anyway():
    """To ask for those who play where nobody is asked for changes nothing; nor does the order in which they are named."""
    band = {"drums": ("drums",), "voice": ("voice", "trumpet")}
    own = Row("who", (Mark(0, "drums"), Mark(40, "")), "drums")
    late = Row("who", (Mark(40, ""),), "drums")
    tune, along = (Row("who", (Mark(5, "trumpet,voice", along=along),), "voice") for along in (False, True))
    assert list(differences(Wishes((own,)), Wishes((late,)), band)) == list(differences(Wishes(), Wishes((tune,)), band)) == []
    assert list(differences(Wishes((own,)), Wishes((late,)))) == [("who", "drums", (0, 40))]
    assert list(differences(Wishes(), Wishes((along,)), band)) == [("who", "voice", (5,))]
    assert list(differences(Wishes(), Wishes((own,)), band)) == [("who", "drums", (40,))]
    assert not list(differences(Wishes((Row("who", (Mark(5, "piano,organ"),), "rest"),)), Wishes((Row("who", (Mark(5, "organ,piano"),), "rest"),))))

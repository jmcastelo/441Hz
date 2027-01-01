"""Chords that a mixed walk is asked for (`hz441.wished_chords`, M57): which on which beat, in which key, and how its harmony goes by them. How they
are written: `test_written_chords`; the rounds of the songs: `test_song_rounds`; in the strip: `test_wish_chords`."""

import dataclasses
import json

import numpy as np
import pytest

from hz441.analysis.harmony import NONE
from hz441.parts import PARTS
from hz441.parts_walk import BAR, JOIN, Choice, PartsWalk, Recorded, from_recipe, to_recipe, turned
from hz441.parts_wishes import older
from hz441.wishes import Mark, Row, Wishes
from hz441.written_chords import by_the_beat, chord

from test_parts_walk import BEATS, SONGS, STEADY, check, material
from test_wished_walks import ROOMY, cuts, fell, key, space_of

FIXED = dataclasses.replace(STEADY, piece=8.0, mix_keys=2)
BOTH = pytest.mark.parametrize("options", [ROOMY, FIXED], ids=["following", "steady"])
USUAL, OTHER = "C F Am G", "Am Am E E Dm Dm F F"         # what the songs play: the first 20 the one, the others the other


def up(chords, by):
    chords = np.asarray(chords)
    return np.where(chords == NONE, NONE, (chords % 12 + by) % 12 + chords // 12 * 12)


def playing(texts, keys, **changes):
    """Songs that go through the chords of a text each, in a key each."""
    chord = np.concatenate([up(np.resize(by_the_beat(text), BEATS), home) for text, home in zip(texts, keys)])
    chances = np.full((SONGS * BEATS, 25), 0.1 / 24, np.float32)
    chances[np.arange(len(chord)), chord] = 0.9
    return material(chances=chances, **changes)


@pytest.fixture(scope="module")
def songs():
    return playing([USUAL] * 20 + [OTHER] * 20, np.random.default_rng(3).integers(0, 12, SONGS))


def chords(*marks):
    return Row("chords", marks)


def walk(m, *rows, options=ROOMY, seconds=0.0, length=None, follow=0.5, row=0, **changes):
    w = PartsWalk(m, row, dataclasses.replace(options, **changes), seconds=length, wishes=Wishes(rows, length, follow))
    if seconds:
        w.more(seconds)
    return w


def names(asked) -> list:
    """What is asked for in each bar: the number of its chord, or None where anything may sound."""
    return [int(beat.argmax()) if beat.sum() == 1 else None for beat in asked[::BAR]]


# --- which on which beat ----------------------------------------------------------------------------------


def test_a_round_repeats_from_its_mark_to_the_next(songs):
    """Half a second a beat, steady: the marks fall on beats 16 and 48."""
    w = walk(songs, key(Mark(0, 0)), chords(Mark(8, USUAL), Mark(24, "Dm G"), Mark(40)), options=FIXED, mix_beat=0.5)
    asked = w.guide.chords
    assert asked.at(12, BAR) is None and names(asked.at(16, 32)) == [0, 5, 21, 7] * 2 and names(asked.at(24, 8)) == [21, 7]
    assert names(asked.at(48, 16)) == [14, 7, 14, 7] and asked.at(80, BAR) is None


def test_bars_that_are_divided(songs):
    asked = walk(songs, key(Mark(0, 0)), chords(Mark(0, "C | Am F | C G Dm -")), options=FIXED).guide.chords.at(0, 12)
    assert [int(beat.argmax()) for beat in asked[:11]] == [0] * 4 + [21, 21, 5, 5, 0, 7, 14] and asked[11].tolist() == [1] * 25


def test_they_sound_in_the_key_that_is_asked_for(songs):
    """And change it where that does."""
    w = walk(songs, key(Mark(0, 2), Mark(16, 7, step=True)), chords(Mark(0, USUAL)), options=FIXED, mix_beat=0.5)
    assert names(w.guide.chords.at(0, 16)) == up([0, 5, 21, 7], 2).tolist() and names(w.guide.chords.at(32, 16)) == up([0, 5, 21, 7], 9).tolist()
    assert w.guide.chords.home is None                                          # (nothing had to be looked for)


def test_whether_any_are_asked_for(songs):
    asked = walk(songs, chords(Mark(0), Mark(16, USUAL), Mark(24)), options=FIXED, mix_beat=0.5).guide.chords
    assert asked.asked() and asked.asked(33) and not asked.asked(32)
    assert not walk(songs, chords(Mark(8))).guide.chords.asked() and not walk(songs).guide.chords.asked()


FORM = Row("section", (Mark(8, "A"), Mark(24, "B"), Mark(37, "A"), Mark(53, "C")))     # A begins on beat 16, and again on beat 74 -> 72 or 76


def test_in_a_return_the_round_goes_on_as_in_the_first_time(songs):
    """Not where it has got to by then: A begins with the same chord both times."""
    w = walk(songs, FORM, key(Mark(0, 0)), chords(Mark(2, USUAL)), options=FIXED, mix_beat=0.5, length=80.0)
    first, again = (w.guide._falls(t) for t in (8, 37))
    asked = w.guide.chords
    assert names(asked.at(first, 16)) == [7, 0, 5, 21] == names(asked.at(again, 16)) and (again - first) % 16
    assert names(asked.at(again + 16, 16)) == names(asked.at(first + 16, 16))
    assert asked.alike(first, again, 32) and not asked.alike(first, again + 4, 32)


def test_after_a_return_the_round_goes_on_from_there(songs):
    """Not from where it would have been without one."""
    w = walk(songs, Row("section", (Mark(2, "A"), Mark(4, "A"), Mark(6, "B"))), key(Mark(0, 0)), chords(Mark(0, "C F G Am")), options=FIXED, mix_beat=0.5, length=80.0)
    assert [names(w.guide.chords.at(beat, BAR))[0] for beat in range(0, 28, 4)] == [0, 5, 5, 7, 21, 0, 5]


def test_a_mark_inside_a_section_begins_anew_in_its_return(songs):
    w = walk(songs, FORM, key(Mark(0, 0)), chords(Mark(2, "C G"), Mark(12, USUAL)), options=FIXED, mix_beat=0.5, length=80.0)
    asked, first, again = w.guide.chords, w.guide._falls(12), w.guide._falls(41)
    assert names(asked.at(first, 16)) == [0, 5, 21, 7] == names(asked.at(again, 16))
    assert names(asked.at(again - 8, 8)) == names(asked.at(first - 8, 8)) and names(asked.at(w.guide._falls(24), 8)) == [21, 7]


def test_after_chords_for_one_section_only_the_round_goes_on(songs):
    """As if they had not been there."""
    form = Row("section", (Mark(8, "A"), Mark(18, "B"), Mark(24, "C")))
    w = walk(songs, form, key(Mark(0, 0)), chords(Mark(4, USUAL), Mark(18, "Dm", here=True)), options=FIXED, mix_beat=0.5, length=80.0)
    assert names(w.guide.chords.at(8, 28)) == [0, 5, 21, 7, 0, 5, 21] and names(w.guide.chords.at(36, 12)) == [14] * 3 and names(w.guide.chords.at(48, 16)) == [21, 7, 0, 5]


def test_two_places_are_alike_if_the_same_is_written(songs):
    """In whichever key it sounds; and nothing is like nothing."""
    asked = walk(songs, key(Mark(0, 0), Mark(24, 5)), chords(Mark(8, USUAL), Mark(40)), options=FIXED, mix_beat=0.5).guide.chords
    assert asked.alike(16, 48, 16) and not asked.alike(16, 52, 16) and asked.alike(0, 80, 8) and not asked.alike(0, 16, 8) and not asked.alike(16, 0, 8)


# --- in which key -------------------------------------------------------------------------------------------


def test_it_is_that_in_which_the_songs_play_them_best():
    """With nobody moved: twelve songs have the round in E♭, as many as are looked at, the others in keys of their own."""
    keys = np.array([3] * 12 + [5, 6, 7, 8] * 7)
    m = playing([USUAL] * SONGS, keys)
    assert walk(m, chords(Mark(8, USUAL)), mix_keys=0, row=13 * BEATS, seconds=20).guide.chords.home == 3
    assert walk(m, chords(Mark(0, USUAL)), mix_keys=0, row=0).guide.chords._key(0) == 3


def test_how_well_each_key_does(songs):
    """The mean of the ten best songs, each at its best place, moved as far as it may be, which costs a little."""
    m = playing([USUAL] * SONGS, [0] * SONGS)
    asked = walk(m, chords(Mark(0, USUAL)), mix_keys=2).guide.chords
    got = asked._in_each_key(by_the_beat(USUAL), asked._places())
    assert got[[0, 1, 2, 10, 11]] == pytest.approx([0.9, 0.885, 0.87, 0.87, 0.885], abs=1e-4) and got[3:10].max() < 0.7
    few = playing([USUAL] * 5 + ["B"] * 35, [0] * SONGS)
    asked = walk(few, chords(Mark(0, USUAL)), mix_keys=0).guide.chords
    assert asked._in_each_key(by_the_beat(USUAL), asked._places())[0] == pytest.approx((0.9 + 0.1 / 24) / 2, abs=1e-4)


def test_where_anything_may_sound_every_song_does():
    m = playing(["C F Dm G"] * SONGS, [0] * SONGS)
    asked = walk(m, chords(Mark(0, "C - - G")), mix_keys=0).guide.chords
    assert asked._in_each_key(by_the_beat("C - - G"), asked._places())[0] == pytest.approx((0.9 + 1 + 1 + 0.9) / 4, abs=1e-4)


def test_long_rounds_are_judged_by_all_their_bars():
    """Songs that have the first four bars in C, and others the last four in D."""
    asked = "C F C F G G F G"
    m = playing(["C F"] * 20 + ["G G F G"] * 20, [0] * 20 + [2] * 20)
    c = walk(m, chords(Mark(0, asked)), mix_keys=0).guide.chords
    got = c._in_each_key(by_the_beat(asked), c._places())
    assert got[[0, 2]] == pytest.approx([(0.9 + 0.9 / 4) / 2] * 2, abs=0.01) and set(np.argsort(got)[-2:]) == {0, 2}


def test_all_marks_of_the_row_count():
    """A verse and its chorus sound in one key: that which does for both."""
    m = playing(["C F"] * 14 + ["Dm Em"] * 13 + ["C F Dm Em"] * 13, [1] * 14 + [6] * 13 + [8] * 13)
    one, both = chords(Mark(0, "C F")), chords(Mark(0, "C F"), Mark(20, "Dm Em"))
    assert walk(m, one, mix_keys=0).guide.chords._key(0) == 1
    assert walk(m, both, mix_keys=0).guide.chords._key(0) != 1


def test_a_near_key_is_preferred(songs):
    """What was played last says which are near, if the songs can play them as well in others."""
    m = playing([USUAL] * SONGS, np.arange(SONGS) % 2 * 6)
    w = walk(m, chords(Mark(40, USUAL)), mix_keys=0)
    for home in (0, 6):
        w.sounding = np.eye(25, dtype=np.float32)[up(np.resize(by_the_beat(USUAL), 64), home)]
        assert w.guide.chords._look(64) == home


def test_how_near_counts_as_much_with_more_marks():
    """The songs in C have them a little better than those in F♯: too little to go there from what was played, for one text as for three."""
    m = playing([USUAL] * SONGS, np.arange(SONGS) % 2 * 6)
    m.chances[np.isin(m.song % 2, 1)] *= 0.93
    for texts in ([USUAL], [USUAL, "Am G C F", "F Am G C"]):
        w = walk(m, chords(*(Mark(10.0 * k, text) for k, text in enumerate(texts))), mix_keys=0)
        w.sounding = np.eye(25, dtype=np.float32)[up(np.resize(by_the_beat(USUAL), 64), 6)]
        assert w.guide.chords._look(64) == 6
    m.chances[np.isin(m.song % 2, 1)] *= 0.9
    assert w.guide.chords._look(64) == 0


def test_no_song_can_carry_the_harmony(songs):
    """Then the key of what was played last will do."""
    w = walk(songs, chords(Mark(0, USUAL)))
    w.pool[:] = False
    w.sounding = np.eye(25, dtype=np.float32)[up(np.resize(by_the_beat(USUAL), 64), 8)]
    assert w.guide.chords._look(64) == 8


def test_after_a_key_that_ends_they_stay_in_it(songs):
    w = walk(songs, key(Mark(0, 4), Mark(10)), chords(Mark(0, USUAL)), options=FIXED, mix_beat=0.5)
    assert w.guide.chords._key(40) == 4 and names(w.guide.chords.at(40, 8))[0] in up([0, 5, 21, 7], 4)


def test_it_is_looked_for_once(songs, monkeypatch):
    w = walk(songs, chords(Mark(8, USUAL), Mark(30, OTHER)), seconds=20)
    home = w.guide.chords.home
    monkeypatch.setattr(type(w.guide.chords), "_look", lambda *a: pytest.fail("again"))
    w.more(80)
    assert home is not None and w.guide.chords.home == home == w.plan.did.home


# --- the harmony goes by them -------------------------------------------------------------------------------


def on_them(w, text, home, a, b):
    """The share of the harmony that is on the chords of a text from beat a to beat b."""
    asked = up(np.resize(by_the_beat(text), b - a), home)
    return float(w.sounding[np.arange(a, b), asked].mean()) / 0.9


@BOTH
def test_the_harmony_has_the_chords(songs, options):
    """From the bar on which each mark falls, in the key that is asked for."""
    rows = key(Mark(0, 5)), chords(Mark(10, USUAL), Mark(40, OTHER))
    w = walk(songs, *rows, options=options, seconds=80)
    check(songs, w)
    a, b = fell(w, 1).values()
    assert a in cuts(w, "rest") and b in cuts(w, "rest")
    assert on_them(w, USUAL, 5, a, b) > 0.9 and on_them(w, OTHER, 5, b, len(w.sounding)) > 0.75
    free = walk(songs, rows[0], options=options, seconds=80)
    assert on_them(free, USUAL, 5, a, b) < 0.6


def test_with_no_key_asked_for(songs):
    w = walk(songs, chords(Mark(10, USUAL)), seconds=60)
    a = fell(w)[0]
    assert on_them(w, USUAL, w.plan.did.home, a, len(w.sounding)) > 0.9 and not w.plan.told[0].why


def test_until_they_are_free(songs):
    """The bars before the first mark, and after one that sets the walk free, are as good as any."""
    w = walk(songs, chords(Mark(10, USUAL), Mark(30)), seconds=60)
    a, b = (beat // BAR for beat in fell(w).values())
    fit = w.plan.did.fit
    assert np.isnan(fit[:a]).all() and np.isnan(fit[b:]).all() and np.nanmin(fit[a:b]) > 0.8 and len(fit) == len(w.plan.did.keys)


def test_the_more_they_count_the_better_they_are_met(songs):
    fits = [np.nanmean(walk(songs, chords(Mark(10, "C E F G"),), seconds=70, follow=follow).plan.did.fit) for follow in (0.1, 1.0)]
    assert fits[0] < fits[1]


def test_nobody_has_them():
    m = playing([USUAL] * SONGS, [0] * SONGS)
    w = walk(m, chords(Mark(10, "C# F# B Bbm")), key(Mark(0, 0)), seconds=60, mix_keys=0)
    why = next(told.why for told in w.plan.told if w.plan.wishes.rows[told.row].what == "chords")
    assert why == "the harmony is on these chords for 0 % of the time"


def test_what_was_not_met_is_told_from_half_on(songs):
    """Of its own bars: what comes before the mark and after the next does not count."""
    w = walk(songs, key(Mark(0, 0)), chords(Mark(10, USUAL), Mark(40)), seconds=60)
    a, b = fell(w, 1).values()
    i, row = w.guide.rows["chords", ""]
    for share, said in ((0.52, False), (0.48, True)):
        w.sounding[:] = 0
        w.sounding[a:b] = w.guide.chords.at(a, b - a) * share
        assert bool(w.guide._why_chords(i, row, 0, a, b, [])) == said


def test_short_pieces_where_no_song_plays_them_for_long():
    """Every song has two bars of the round, and then two others; the harmony is made of such halves."""
    m = playing(["C F D E", "Am G B Bb"] * 20, [0] * SONGS)
    w = walk(m, key(Mark(0, 0)), chords(Mark(10, USUAL)), seconds=60, mix_keys=0, follow=1.0)
    a = fell(w, 1)[0]
    lengths = [p.beats for p in w.harmony if p.on >= a]
    assert set(lengths[:-1]) == {8} and np.nanmean(w.plan.did.fit) > 0.85
    assert max(p.beats for p in w.harmony if p.on < a) > 8


@pytest.mark.parametrize("beats, tried", [(32, [32, 16, 8]), (24, [24, 12, 8]), (12, [12, 8]), (8, [8]), (4, [4])])
def test_the_lengths_that_are_tried(songs, monkeypatch, beats, tried):
    """Halves, by whole bars, down to two. The company they would find is looked at for the one taken only; without chords there is one."""
    for rows in ((chords(Mark(0, USUAL)),), (key(Mark(0, 5)),)):
        w, asked = walk(songs, *rows, seconds=10), []
        monkeypatch.setattr(w, "_lead_for", lambda n, now, jump, alone=False, asked=asked: (asked.append((n, alone)), (None, False))[1])
        assert w._lead_on(beats, 0.5, None) == (None, False, beats)
        several = rows[0].what == "chords" and len(tried) > 1
        assert asked == [(n, True) for n in tried if several] + [(beats, False)]


@pytest.mark.parametrize("half, beats", [(1.09, 32), (1.11, 16)])
def test_what_a_shorter_piece_has_to_be_worth(songs, monkeypatch, half, beats):
    """A tenth more for each halving."""
    w = walk(songs, chords(Mark(0, USUAL)), seconds=10)
    worth = {32: 1.0, 16: half, 8: 1.19}
    monkeypatch.setattr(w, "_lead_for", lambda n, now, jump, alone=False: (Choice(0, 0, 0.0, worth[n], "rest"), False))
    assert w._lead_on(32, 0.5, None)[2] == beats


def test_long_ones_where_songs_do(songs):
    """A piece of eight bars that has them all is not cut in halves."""
    w = walk(songs, chords(Mark(10, USUAL)), seconds=90)
    assert np.median([p.beats for p in w.harmony if p.on >= fell(w)[0]]) == 32


def test_the_same_song_may_play_on():
    """If it alone has the chords, though songs are not to come again so soon. (Nobody else has a bass or a tune for them, so none is asked for.)"""
    m = playing([USUAL] + ["B Bbm F# G#"] * 39, [0] * SONGS)
    rows = key(Mark(0, 0)), chords(Mark(10, "F G C Am")), *(Row("who", (Mark(0, ""),), lane) for lane in ("bass", "voice"))
    w = walk(m, *rows, seconds=60, mix_keys=0, no_repeat=6, piece=4.0, row=5 * BEATS)
    a = fell(w, 1)[0]
    assert {p.track_id for p in w.harmony if p.on >= a} == {100} and len([p for p in w.harmony if p.on >= a]) > 2


def test_a_song_is_not_asked_for_the_chords_that_were_due():
    """Where a mark falls the harmony goes over to its first chords: those that its song would have had next count no more."""
    m = playing([USUAL] * 20 + ["Dm E Dm E"] * 20, [0] * SONGS)
    w = walk(m, key(Mark(0, 0)), chords(Mark(20, "Dm E")), seconds=50, mix_keys=0)
    a = fell(w, 1)[0]
    assert on_them(w, "Dm E", 0, a, len(w.sounding)) > 0.95


def test_what_comes_is_compared_with_what_was_and_what_is_asked_for(songs, monkeypatch):
    """The beats before the join with those just played, those after it with the chords asked for; without any, with those that were due."""
    given, choose = [], PartsWalk._choose
    monkeypatch.setattr(PartsWalk, "_choose", lambda self, offers, pace, sounding, before=0, **more: (
        given.append((sounding, before)), choose(self, offers, pace, sounding, before=before, **more))[1])
    w = walk(songs, key(Mark(0, 5)), chords(Mark(10, USUAL)))
    now = w.plan.beat
    while w.plan.length < 10 or not w.guide.fell:
        w.more(w.plan.length + 1)
    t, last = w.ends["rest"], w.last["rest"]
    given.clear()
    w._lead_for(16, now, None)
    sounding, before = given[0]
    end = last.row + last.beats
    assert len(sounding) == before + JOIN and (sounding[before:] == w.guide.chords.at(t, JOIN)).all()
    assert np.allclose(sounding[:before], turned(songs.chances[end - before:end], last.up))


def test_another_piece_of_the_harmony_has_them_too():
    """Also with nobody beside it whom it could follow. What is told of the walk goes by the new one."""
    m = playing([USUAL] * 20 + [OTHER] * 20, [0] * SONGS)
    alone = Row("who", (Mark(0, ""),), "bass"), Row("who", (Mark(0, ""),), "voice")
    w = walk(m, key(Mark(0, 0)), chords(Mark(10, USUAL)), *alone, seconds=60, no_repeat=2)
    p = next(p for p in w.plan.lanes["rest"].pieces if p.on > fell(w, 1)[0])
    for tried in range(3):
        new = w.another(p, range(100, 100 + tried))
        assert new is not None and new.track_id < 120 and new.up == 0 and w.exchange(p, new)
        assert w.plan.did.fit[p.on // BAR:(p.on + p.beats) // BAR].mean() > 0.89
        p = new


def test_other_chords_in_one_return_only(songs):
    """Then the harmony cannot come back with the pieces that it had, where they are otherwise."""
    form = Row("section", (Mark(10, "A"), Mark(30, "B"), Mark(50, "A")))
    rows = form, key(Mark(0, 5)), chords(Mark(10, USUAL), Mark(50, OTHER, here=True))
    w = PartsWalk(songs, 0, FIXED, seconds=70.0, wishes=Wishes(rows, 70.0, back="same"))
    w.more(70)
    a, first = w.guide._falls(50), w.guide._falls(10)
    assert not w.guide.as_first("rest", a, first, 16, "rest") and w.guide.as_first("bass", a, first, 16, "bass")
    assert on_them(w, OTHER, 5, a, a + 32) > 0.75


def test_the_key_counts_beside_them(songs):
    """Both are worth what each is alone."""
    row, chosen = np.array([3 * BEATS + 8]), chords(Mark(0, USUAL))
    both, alone = (walk(songs, key(Mark(0, 5)), *rows, options=FIXED)._chords_wished(16, 16) for rows in ((chosen,), ()))
    w = walk(songs, chosen, options=FIXED)
    w.guide.chords.home = 5
    lone = w._chords_wished(16, 16)
    for up_ in (-1, 0, 2):
        assert both("rest", row, up_) == pytest.approx(alone("rest", row, up_) + lone("rest", row, up_)) and alone("rest", row, up_) > 0


def test_lengths_are_compared_without_a_look_at_the_company(songs, monkeypatch):
    """That takes long, and says little of how long a piece should be."""
    w = walk(songs, chords(Mark(0, USUAL)), seconds=10)
    monkeypatch.setattr(w, "_company", lambda *a: pytest.fail("looked for company"))
    assert w._lead_for(16, 0.5, None, alone=True)[0] is not None


def test_a_section_that_comes_back_with_the_same_pieces(songs):
    """Its round is in the same place, so what the harmony played does again."""
    form = Row("section", (Mark(10, "A"), Mark(30, "B"), Mark(53, "A")))
    w = PartsWalk(songs, 0, FIXED, seconds=73.0, wishes=Wishes((form, chords(Mark(4, USUAL))), 73.0, back="same"))
    w.more(73)
    again = [p for p in w.harmony if p.of >= 0]
    assert again and np.nanmin(w.plan.did.fit) > 0.89


# --- planned again, and kept ----------------------------------------------------------------------------------


def test_planned_bit_by_bit_it_is_the_same_walk(songs):
    rows = chords(Mark(10, USUAL), Mark(30, "Dm G")), Row("section", (Mark(5, "A"), Mark(25, "B"), Mark(45, "A")))
    whole, bits = walk(songs, *rows, seconds=65, length=65.0), walk(songs, *rows, length=65.0)
    for t in range(3, 66, 7):
        bits.more(t)
    bits.more(65)
    assert [(p.lane, p.on, p.row, p.up) for p in whole.plan.pieces] == [(p.lane, p.on, p.row, p.up) for p in bits.plan.pieces]


def test_what_is_told_decides_nothing(songs):
    """The key in which they sound is looked for when the harmony is first chosen by them, not when one asks what came of the first piece."""
    w = walk(songs, chords(Mark(0, USUAL)))
    i, row = w.guide.rows["chords", ""]
    assert np.isnan(w.guide.chords.fit(0, 8)).all() and w.guide._why_chords(i, row, 0, 0, 32, []) == "" and w.guide.chords.home is None
    w.more(60)
    assert w.plan.did.home is not None and not np.isnan(w.plan.did.fit).any()


@BOTH
def test_other_chords_concern_all_lanes(songs, options):
    """From their mark on, also if another mark's chords are changed; the others are chosen beside the harmony."""
    w = walk(songs, chords(Mark(10, USUAL), Mark(40, "Dm G")), options=options, seconds=60, length=60.0)
    old = older(w.plan, Wishes((chords(Mark(10, USUAL), Mark(40, "Dm F")),), 60.0))
    assert set(old) == set(PARTS) and len(set(old.values())) == 1 and old["rest"] == fell(w)[1]
    assert not older(w.plan, w.plan.wishes)


def test_planned_again_the_others_stay_in_their_key(songs):
    """What was played by them sounds on, and what comes is to belong to it; if nothing was, they may go elsewhere."""
    w = walk(songs, chords(Mark(10, USUAL), Mark(40, "Dm G")), seconds=60, length=60.0)
    home = w.plan.did.home
    w.guide.chords.home = other = (home + 6) % 12
    late, early = (Wishes((chords(Mark(at, USUAL), Mark(40, "Dm F")),), 60.0) for at in (10, 9))
    assert w.again(late, []).guide.chords.home == other
    assert w.again(early, []).guide.chords.home in (None, home)


def test_a_walk_that_was_kept_goes_on_in_the_key_that_they_had(songs):
    """It is told by what was played, not looked for again: that would find another. Planned on by other wishes, they stay in it."""
    w = walk(songs, chords(Mark(10, USUAL)), length=60.0)
    w.guide.chords.home = other = (w.guide.chords._look(0) + 5) % 12
    w.more(60)
    assert w.guide.chords._look(0) != other
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, space_of(songs)[1], "all")))
    kept = PartsWalk.saved(from_recipe(data, *space_of(songs))[0], songs, w.options)
    home = kept.guide.chords.home
    assert home == other == w.guide.chords.home_played()
    assert kept.again(Wishes((chords(Mark(10, USUAL), Mark(40, "Dm G")),), 60.0), []).guide.chords.home == home


def test_the_chords_are_in_the_recipe(songs):
    w = walk(songs, chords(Mark(10, USUAL)), seconds=60, length=60.0)
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, space_of(songs)[1], "all")))
    plan, missing = from_recipe(data, *space_of(songs))
    assert not missing and plan.wishes == w.plan.wishes and plan.told == w.plan.told and w.plan.did.home is not None
    got = Recorded(plan, w.options)
    assert got.plan.wishes.rows == (chords(Mark(10, USUAL)),)


def test_the_key_they_had_is_found_by_what_was_played(songs):
    """None where one was asked for, or no chords were."""
    w = walk(songs, chords(Mark(10, USUAL)), seconds=60)
    assert w.guide.chords.home_played() == w.plan.did.home
    assert walk(songs, key(Mark(0, 4)), chords(Mark(10, USUAL)), seconds=30).guide.chords.home_played() is None
    assert walk(songs, seconds=30).guide.chords.home_played() is None
    assert walk(songs, chords(Mark(40, USUAL)), seconds=20).guide.chords.home_played() is None


def test_without_chords_nothing_is_looked_for(songs, monkeypatch):
    from hz441.wished_chords import WishedChords

    monkeypatch.setattr(WishedChords, "_look", lambda *a: pytest.fail("looked for a key"))
    w = walk(songs, key(Mark(5, 3)), chords(Mark(8)), seconds=40)
    assert w.plan.did.home is None and np.isnan(w.plan.did.fit).all()


def test_the_songs_chords_are_what_was_meant():
    """(of the made-up songs above)"""
    m = playing([USUAL] * SONGS, [2] * SONGS)
    assert m.chord[:16:4].tolist() == [chord(name) for name in ("D", "G", "Bm", "A")]

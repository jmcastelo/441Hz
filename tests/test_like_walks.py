"""Walks that are like a song (`hz441.wishes.Like`, M57): it and its versions are not heard, or it plays some lanes itself and the others
play with it. The marks that are made of a song are in `test_like_song`, where any walk starts in `test_parts_start`."""

import dataclasses
import json

import numpy as np
import pytest

from hz441.analysis.parts import FLOOR
from hz441.parts import PARTS
from hz441.parts_walk import BAR, PartsWalk, Recorded, Unfit, from_recipe, to_recipe
from hz441.wishes import Like, Mark, Row, Wishes
from test_parts_walk import BEATS, SONGS, check, material
from test_wished_walks import ROOMY, key, pieces, space_of, tempo

HERS = 105                  # the song that plays itself: no part of it is missing
AT = 2.0                    # s: a little after its start


@pytest.fixture(scope="module")
def songs():
    return material()


def like(m, *rows, keep=("voice",), start=AT, track_id=HERS, length=60.0, more=None, options=ROOMY, **changes):
    w = PartsWalk.anywhere(m, dataclasses.replace(options, **changes), None, length, Wishes(rows, length, like=Like(track_id, start, keep)))
    w.more(more or length or 60)
    return w


def lane_of(w, lane):
    return w.plan.lanes[lane].pieces


def begins(m) -> int:
    """The beat at which it begins to play itself: the first from there on."""
    a = (HERS - 100) * BEATS
    return a + int((m.times[a:a + BEATS] < AT).sum())


# --- a song that is not heard -------------------------------------------------------------------------


def test_the_song_is_not_heard(songs):
    w = like(songs, keep=())
    assert w.plan.songs() and HERS not in w.plan.songs() and not w.own
    without = PartsWalk.anywhere(songs, ROOMY, [HERS, 107], 60.0, Wishes(like=Like(HERS)))
    assert without.plan.track_id == 107


def test_nor_are_its_versions():
    m = material(titles=[f"Song {k // 2}" for k in range(SONGS)])           # (each song twice)
    w = like(m, keep=(), track_id=104, more=60)
    assert not {104, 105} & w.plan.songs()
    w = PartsWalk(m, 0, ROOMY, wishes=Wishes(like=Like(104)))
    assert not w.pool[4:6].any() and w.pool.sum() == SONGS - 2


def test_it_is_left_out_with_no_marks_at_all():
    """All ticks off: the wishes are empty, but for the song."""
    m = material()
    with pytest.raises(Unfit, match="no song to mix"):
        PartsWalk.anywhere(m, ROOMY, [HERS], 60.0, Wishes(like=Like(HERS)))


def test_a_handover_knows_nothing_of_it(songs):
    w = PartsWalk(songs, 0, dataclasses.replace(ROOMY, mix="handover"), [100, HERS], wishes=Wishes(like=Like(HERS, 0.0, ("voice",))))
    assert w.pool[HERS - 100] and not w.own and w.plan.wishes == Wishes()


# --- a song that plays lanes itself -------------------------------------------------------------------


@pytest.mark.parametrize("steady", [False, True])
@pytest.mark.parametrize("keep", [("voice",), ("rest",), ("drums",), ("bass", "voice"), PARTS], ids="-".join)
def test_what_it_keeps_it_plays_all_along(songs, keep, steady):
    w = like(songs, keep=keep, mix_steady=steady, mix_beat=0.3 if steady else 0.0)
    check(songs, w)
    row = begins(songs)
    for lane in PARTS:
        assert {p.track_id == HERS for p in lane_of(w, lane)} == {lane in keep}, lane
        if lane in keep:
            assert all((p.row, p.up, p.gain_db, p.bend, p.source) == (row + p.on, 0, 0.0, 0.0, lane) for p in lane_of(w, lane))


def test_the_walk_has_its_beats(songs):
    """Whatever tempo is asked for."""
    row = begins(songs)
    for rows in ((), (tempo(Mark(0, 200), Mark(20, 60)),)):
        w = like(songs, *rows)
        assert np.allclose(w.plan.grid[:-1], songs.times[row:][:len(w.plan.grid) - 1] - songs.times[row])
        assert all(p.at == pytest.approx(p.start - songs.times[row]) for p in lane_of(w, "voice"))


def test_it_ends_with_the_song(songs):
    """Or before, if it is to be shorter; in whole bars."""
    left = songs.ends[(HERS - 99) * BEATS - 1] - songs.times[begins(songs)]
    w = like(songs, length=None, more=1000)
    assert w.ended and left - 3 < w.plan.length <= left + 1e-6
    assert like(songs, length=1000.0, more=1000).plan.length == w.plan.length
    assert all(w.plan.lanes[lane].pieces[-1].fade[1] == 1 for lane in PARTS)                # (and fades there, as any walk)
    w = like(songs, length=30.0)
    assert w.ended and abs(w.plan.length - 30) < 1.5
    assert [w.plan.end(lane) for lane in PARTS] == pytest.approx([w.plan.length] * 4) and w.limit % BAR == 0


def test_a_shorter_walk_stops_earlier(songs):
    """What is asked for stays beside what the song plays then: it is not pressed into less time."""
    silent, beat = Row("who", (Mark(0, None), Mark(20, ""), Mark(26, None), Mark(45, "")), "drums"), begins(songs)
    asked = Wishes((silent, Row("section", (Mark(0, "A"), Mark(20, "B"), Mark(40, "A")))), 60.0, like=Like(HERS, AT, ("voice",)))
    whole, short = (PartsWalk.anywhere(songs, ROOMY, None, length, asked) for length in (60.0, 30.0))
    for w in (whole, short):
        w.more(60)
        gaps = [(a.at + a.length, b.at) for a, b in zip(lane_of(w, "drums"), lane_of(w, "drums")[1:]) if b.at > a.at + a.length + 0.1]
        assert w.row == beat and gaps[0] == pytest.approx((20, 26), abs=1.5)
    assert short.ended and short.plan.length == pytest.approx(30, abs=1.5) and short.plan.wishes.rows == whole.plan.wishes.rows
    assert len(short.plan.told) == 5 < len(whole.plan.told)                                 # (of what comes after its end nothing is said)
    assert [(p.at, p.row) for p in lane_of(short, "bass") if p.at < 18] == [(p.at, p.row) for p in lane_of(whole, "bass") if p.at < 18]


@pytest.mark.parametrize("pause", [(2, 3), (0, 1), (60, 75)], ids=["in its first bar", "on its first beat", "in the middle"])
def test_a_pause_is_part_of_the_song(pause):
    """It plays on after it, and the walk ends with the last of its beats that is heard, in whole bars."""
    a, last = (HERS - 100) * BEATS, BEATS - 9                                             # (a beat less than another bar)
    audible = np.ones(SONGS * BEATS, bool)
    audible[a + pause[0]:a + pause[1]] = audible[a + last:a + BEATS] = False
    m = material(audible=audible)
    w = like(m, start=0.0, length=None, more=1000)
    whole = last // BAR * BAR
    assert w.ended and w.limit == whole and w.plan.length == pytest.approx(m.ends[a + whole - 1] - m.times[a])
    assert sum(p.beats for p in lane_of(w, "voice")) == whole and {p.track_id for p in lane_of(w, "voice")} == {HERS}
    assert like(m, start=0.0, length=30.0).plan.length == pytest.approx(30, abs=1.5)


def test_a_walk_that_only_starts_with_a_song_leaves_it_before_a_pause():
    """Nothing keeps it there: no lane plays into the silence."""
    audible = np.ones(SONGS * BEATS, bool)
    audible[BAR + 2:3 * BAR] = False
    w = PartsWalk(material(audible=audible), 0, ROOMY)
    w.more(20)
    assert w.run == BAR + 2 and all(p.on + p.beats <= BAR + 2 for p in w.plan.pieces if p.row < BAR + 2)


@pytest.mark.parametrize("left", [0, 1, BAR - 1])
def test_a_song_with_no_bar_left_cannot_play_itself(left):
    """Rather than a walk of no length."""
    a = (HERS - 100) * BEATS
    audible = np.ones(SONGS * BEATS, bool)
    audible[a + left:a + BEATS] = False
    with pytest.raises(Unfit, match="no whole bar left"):
        like(material(audible=audible), start=0.0)


def test_from_the_beat_that_is_there_or_the_next(songs):
    row = begins(songs)
    for start, first in ((songs.times[row], row), (songs.times[row] + 0.1, row + 1), (0.0, (HERS - 100) * BEATS)):
        assert like(songs, start=float(start), more=5).row == first
    end = (HERS - 99) * BEATS
    assert like(songs, start=float(songs.times[end - BAR]), length=None, more=5).row == end - BAR           # (its last bar)
    with pytest.raises(Unfit, match="no whole bar left"):
        like(songs, start=1e6)


def test_the_others_play_what_fits_it(songs):
    """The harmony of the others agrees with its voice, though nobody hears its own, if its chords are asked for."""
    a = begins(songs)
    for seed in range(3):
        w = like(songs, Row("key", (Mark(0, 0),)), Row("chords", (Mark(0, "F Am G C"),)), keep=("voice",), length=60.0, seed=seed)
        heard = w.sounding[:len(w.beats)].argmax(1)
        n = min(len(heard), w.limit)
        assert (heard[:n] == songs.chord[a:a + n]).mean() > 0.9
    w = like(songs, keep=("rest",))
    a, n = begins(songs), w.limit
    assert (w.sounding[:n].argmax(1) == songs.chord[a:a + n]).all()                    # its own harmony


def test_only_what_has_notes_is_said_to_agree(songs):
    """A kept bass fits the harmony's chords more or less well; of kept drums nothing is known."""
    for lane, known in (("bass", True), ("drums", False)):
        assert all(np.isnan(p.distance) != known for p in lane_of(like(songs, keep=(lane,)), lane))


def test_how_well_its_own_part_agrees_is_told(songs):
    """With the harmony that is heard, that of others or its own."""
    for keep in (("bass",), ("bass", "rest")):
        w = like(songs, keep=keep)
        own = lane_of(w, "bass")
        assert len(own) > 3 and all(1 - p.distance == pytest.approx(w._agrees(p.row, 0, w.sounding[p.on:p.on + p.beats])) for p in own)
    assert min(1 - p.distance for p in own) > 0.6


def test_the_others_are_as_loud_as_its_own():
    m = material(loud=np.linspace(-20, -18, SONGS))
    a = (HERS - 100) * BEATS
    m.level["bass"][a:a + BEATS] = -4.0
    w = like(m)
    assert w.reference["bass"] == pytest.approx(-4 + m.loud[HERS - 100])
    assert all(p.gain_db == pytest.approx(6 + m.loud[HERS - 100] - m.loud[p.track_id - 100]) for p in lane_of(w, "bass"))
    assert {p.gain_db for p in lane_of(w, "voice")} == {0.0}


def test_louder_where_it_is_not_so_itself():
    """What it is louder already, all its lanes together, than it is on the whole, it is not turned up by."""
    m = material()
    a = begins(m)
    m.level["voice"][a:a + 64], m.level["voice"][a + 64:a + 128] = -10.0, -4.0
    calm = like(m, length=None, more=100)
    assert {p.gain_db for p in lane_of(calm, "voice")} == {0.0}
    at = float(calm.plan.when(64))
    w = like(m, Row("loudness", (Mark(0, -3), Mark(at, 3))), length=None, more=100)
    whole = 0.3 + float(np.mean(10 ** (m.level["voice"][a:a + len(w.beats)] / 10)))         # (the power: the other three are at -10 dB)
    soft, loud = ({round(p.gain_db, 2) for p in lane_of(w, "voice") if (p.on < 64) == first and p.on + p.beats <= 128} for first in (True, False))
    assert soft == {round(-3 - 10 * np.log10(0.4 / whole), 2)} and loud == {round(3 - 10 * np.log10((0.3 + 10 ** -0.4) / whole), 2)}
    assert min(loud) < 2.2 and min(soft) > -2


def test_who_plays_there(songs):
    """Its own lane rests where nobody is to play; the harmony goes on unheard. Whoever else is asked for does not play for it."""
    for lane in ("voice", "rest"):
        w = like(songs, Row("who", (Mark(0), Mark(10, "")), lane), keep=(lane,))
        assert lane_of(w, lane) and all(p.at < 10.5 for p in lane_of(w, lane)) and w.ends[lane] == w.limit
    a = begins(songs)
    assert (w.sounding[:w.limit].argmax(1) == songs.chord[a:a + w.limit]).all()
    w = like(songs, Row("who", (Mark(0, "saxophone"),), "voice"))
    assert {p.source for p in lane_of(w, "voice")} == {"voice"}


def test_a_section_that_comes_back_does_not_change_it(songs):
    w = like(songs, Row("section", (Mark(0, "A"), Mark(12, "B"), Mark(24, "A"), Mark(36, "B"))), key(Mark(0, 3)))
    check(songs, w)
    assert all(p.row == w.row + p.on for p in lane_of(w, "voice")) and not {p.track_id for p in lane_of(w, "bass")} & {HERS}


def test_no_other_piece_in_its_place(songs):
    w = like(songs)
    assert all("plays itself" in w.why_not(p) for p in lane_of(w, "voice"))
    other = next(p for p in lane_of(w, "bass") if p.at > 1)
    assert w.why_not(other) == "" and (new := w.another(other)) and new.track_id not in (HERS, other.track_id)


def test_it_must_be_there(songs):
    with pytest.raises(Unfit, match="not among these"):
        like(songs, track_id=7)
    apart = material(ready=np.arange(SONGS) != HERS - 100)
    with pytest.raises(Unfit, match="not separated"):
        like(apart)


def test_a_song_that_is_no_choice_for_the_others_may_play_itself(songs):
    """The pool is whom to choose from."""
    w = PartsWalk.anywhere(songs, ROOMY, [100, 103, 104, 108], 40.0, Wishes(like=Like(HERS, AT, ("voice",))))
    w.more(40)
    assert {p.track_id for p in lane_of(w, "voice")} == {HERS} and w.plan.songs() <= {HERS, 100, 103, 104, 108}


def test_the_same_however_it_grows(songs):
    whole, bit = like(songs, length=50.0), like(songs, length=50.0, more=3)
    while not bit.ended:
        bit.more(7)
    assert pieces(whole) == pieces(bit)


# --- planned again, and kept --------------------------------------------------------------------------


def test_other_lanes_of_it_are_another_walk(songs):
    """Nothing stays: the beats are others."""
    w = like(songs)
    others = w.plan.wishes
    for keep in ((), ("rest",), ("rest", "voice")):
        new = w.again(dataclasses.replace(others, like=Like(HERS, AT, keep)))
        new.more(60)
        assert new.own == keep and pieces(new) == pieces(like(songs, keep=keep))
    assert w.own == ("voice",) and {p.track_id for p in lane_of(w, "voice")} == {HERS}


def test_with_few_other_songs_too(songs):
    new = like(songs).again(Wishes((), 60.0, like=Like(HERS, AT, ("rest",))), few=1.0)
    assert new.options.mix_few == 1.0 and not new.plan.pieces


def test_other_marks_for_the_same_lanes(songs):
    """What they do not change stays, and it plays on in step."""
    w = like(songs)
    new = w.again(dataclasses.replace(w.plan.wishes, rows=(Row("who", (Mark(0), Mark(30, "")), "bass"),)))
    new.more(60)
    check(songs, new, gaps=True)
    assert pieces(new)[:6] == pieces(w)[:6] and new.own == ("voice",) and new.plan.grid == pytest.approx(w.plan.grid)
    assert all(p.at < 31 for p in lane_of(new, "bass")) and all(p.row == new.row + p.on for p in lane_of(new, "voice"))
    assert new.plan.length == w.plan.length


def test_another_song_to_be_like_that_plays_nothing_changes_nothing(songs):
    """Only who may be chosen from then on."""
    w = like(songs, keep=(), more=20)
    assert w.wish(dataclasses.replace(w.plan.wishes, like=Like(110))) and not w.pool[10] and w.pool[HERS - 100]


def recorded(w, m, tid=None):
    """Through a file; its song may have another number here."""
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, space_of(m)[1], "all")))
    space, tracks, parts = space_of(m)
    plan, missing = from_recipe(data, space, tracks, parts)
    assert not missing
    return plan, data


@pytest.mark.parametrize("keep", [(), ("voice",)], ids=["not heard", "voice"])
def test_a_recipe_knows_the_song(songs, keep):
    w = like(songs, key(Mark(0, 3)), keep=keep)
    plan, data = recorded(w, songs)
    assert data["like"]["path"] == f"/music/{HERS}.flac" and plan.wishes == w.plan.wishes
    assert Recorded(plan, w.options).plan.wishes.like == Like(HERS, AT, keep)
    back = PartsWalk.saved(plan, songs, w.options)
    assert back.own == keep and back.row == w.row and back.ended and not back.pool[HERS - 100]
    new, by = back.again(dataclasses.replace(w.plan.wishes, follow=0.9)), w.again(dataclasses.replace(w.plan.wishes, follow=0.9))
    for one in (new, by):
        one.more(60)
    assert new.plan.length == pytest.approx(by.plan.length, abs=2.5) and new.own == keep


def test_a_recipe_with_nothing_but_the_song(songs):
    plan, data = recorded(like(songs, keep=(), length=None), songs)
    assert plan.wishes == Wishes(like=Like(HERS, AT)) and "like" in data


def test_a_recipe_whose_song_is_another_number_here(songs):
    """Or is not there: it goes on without."""
    data = recorded(like(songs, key(Mark(0, 3)), keep=()), songs)[1]
    space, tracks, parts = space_of(songs)
    moved = tracks | {900: tracks[HERS]}
    del moved[HERS]
    assert from_recipe(data, space, moved, parts)[0].wishes.like in (None, Like(900, AT))
    assert from_recipe(data, space, {t: one for t, one in tracks.items() if t != HERS}, parts)[0].wishes == Wishes((key(Mark(0, 3)),), 60.0)


def test_a_saved_walk_whose_own_lane_is_silent_at_first():
    m = material()
    m.level["voice"][(HERS - 100) * BEATS:(HERS - 99) * BEATS] = FLOOR
    w = like(m, Row("who", (Mark(0, ""),), "voice"))
    assert not lane_of(w, "voice")
    back = PartsWalk.saved(recorded(w, m)[0], m, w.options)
    assert back.row == w.row and back.own == ("voice",)


def test_a_start_that_was_moved_is_known_again():
    m = material(tuning=np.zeros(SONGS))
    w = PartsWalk(m, 0, ROOMY, seconds=60.0, up=2)
    w.more(60)
    check(m, w)
    assert {p.up for p in w.plan.pieces if p.on == 0 and p.lane != "drums"} == {2}
    assert PartsWalk.saved(recorded(w, m)[0], m, w.options).up == 2
    assert PartsWalk(m, 0, dataclasses.replace(ROOMY, mix="handover"), up=2).up == 0

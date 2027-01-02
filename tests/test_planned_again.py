"""A walk that mixes parts, planned again by other wishes (`PartsWalk.again`, `wish`, `saved`; `parts_wishes.older`; M57): what is out of date,
what stays, and how it goes on."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.parts_walk import BAR, PartsWalk, from_recipe, to_recipe
from hz441.parts_wishes import older
from hz441.wishes import Mark, Row, Wishes

from test_bands import EVERYONE, with_instruments
from test_parts_walk import HAND, PATCH, STEADY, material
from test_wished_walks import fell, key, pieces, tempo

ROOMY = dataclasses.replace(PATCH, piece=8.0, mix_keys=2)
FIXED = dataclasses.replace(STEADY, piece=8.0, mix_keys=2)
BOTH = pytest.mark.parametrize("options", [ROOMY, FIXED], ids=["following", "steady"])


@pytest.fixture(scope="module")
def songs():
    return with_instruments()


def planned(m, *rows, options=ROOMY, length=90.0, upto=90.0, follow=0.5):
    w = PartsWalk(m, 0, options, seconds=length, wishes=Wishes(rows, length, follow))
    w.more(upto)
    return w


def drums(*marks):
    return Row("busy", marks, "drums")


def told(w):
    return [(t.row, t.mark, t.why) for t in w.plan.told]


def sound(w, lane):
    """The lane, as far as it is alike whoever planned it: what it plays, where."""
    return [(p.on, p.row, p.beats, p.up, p.source) for p in w.plan.lanes[lane].pieces]


def before(w, lane, beat):
    return [(on, row, min(beats, beat - on), up, who) for on, row, beats, up, who in sound(w, lane) if on < beat]


# --- what is out of date ------------------------------------------------------------------------------


@BOTH
@pytest.mark.parametrize("row, lanes", [
    (drums(Mark(40, 1)), {"drums"}),
    (Row("who", (Mark(40, ""),), "voice"), {"voice"}),
    (Row("loudness", (Mark(40, -9),), "bass"), {"bass"}),
    (Row("loudness", (Mark(40, -9),)), set(PARTS)),
    (key(Mark(40, 4)), set(PARTS)),
    (Row("chords", (Mark(40, "C F"),)), set(PARTS)),
    (tempo(Mark(40, 90)), set(PARTS)),
    (Row("busy", (Mark(40, 1),), "rest"), set(PARTS)),              # the others are chosen beside the harmony
    (Row("who", (Mark(40, "saxophone", along=True),), "voice"), set(PARTS)),
    (Row("who", (Mark(40, "saxophone"),), "voice"), {"voice"}),
], ids=["busy drums", "no tune", "soft bass", "soft walk", "key", "chords", "tempo", "busy harmony", "solo", "saxophone"])
def test_the_lanes_that_a_wish_concerns(songs, options, row, lanes):
    w = planned(songs, options=options)
    beat = w.plan.bar_at(40)
    assert older(w.plan, Wishes((row,), 90.0)) == dict.fromkeys(lanes, beat) and abs(w.plan.when(beat) - 40) <= BAR * 0.6


def test_nothing_is_out_of_date_before_it_is_planned(songs):
    w = planned(songs, upto=20.0)
    far = max(w.ends.values())
    assert not older(w.plan, Wishes((key(Mark(w.plan.when(w.ends["rest"]) + 9, 3), Mark(80)),), 90.0))
    assert older(w.plan, Wishes((key(Mark(5, 3)),), 90.0)) == dict.fromkeys(PARTS, w.plan.bar_at(5)) and w.ends["rest"] == far
    assert not older(w.plan, w.plan.wishes)


def test_only_the_lanes_that_are_planned_so_far(songs):
    """The harmony is planned further than the others."""
    w = planned(songs, upto=20.0)
    short = min(w.ends, key=w.ends.get)
    beat = w.ends[short]
    assert set(older(w.plan, Wishes((Row("loudness", (Mark(w.plan.when(beat), 3),)),)))) == {lane for lane in PARTS if w.ends[lane] > beat}


def test_a_mark_is_out_of_date_from_where_it_fell(songs):
    w = planned(songs, key(Mark(41.3, 3)))
    beat = fell(w)[0]
    w.plan.told = tuple(dataclasses.replace(t, at=w.plan.when(beat - BAR)) for t in w.plan.told)       # (as if the harmony had put it there)
    assert older(w.plan, Wishes((key(Mark(41.3, 4)),), 90.0)) == dict.fromkeys(PARTS, beat - BAR)


def test_moved_a_mark_is_out_of_date_from_the_earlier_place(songs):
    w = planned(songs, drums(Mark(50, 1)))
    assert older(w.plan, Wishes((drums(Mark(30, 1)),), 90.0)) == {"drums": w.plan.bar_at(30)}
    assert older(w.plan, Wishes((drums(Mark(70, 1)),), 90.0)) == {"drums": fell(w)[0]}


# --- planned again ------------------------------------------------------------------------------------


@BOTH
def test_what_comes_before_stays(songs, options):
    """Piece by piece, the last of them cut short; and so does all of the walk that it was made from."""
    w = planned(songs, options=options)
    was, wanted, beat = pieces(w), Wishes((key(Mark(40, 4)),), 90.0), w.plan.bar_at(40)
    a = w.again(wanted)
    assert all(a.ends[lane] == beat == sum(p.beats for p in a.plan.lanes[lane].pieces) for lane in PARTS) and not a.ended
    a.more(90)
    for lane in PARTS:
        assert before(a, lane, beat) == before(w, lane, beat) and sound(a, lane) != sound(w, lane), lane
    assert pieces(w) == was and w.plan.wishes == Wishes(length=90.0) and a.plan.wishes == wanted
    assert a.ended and a.plan.ends and abs(a.time - 90) < 3


@BOTH
def test_lanes_that_nobody_asked_to_change_stay_whole(songs, options):
    w = planned(songs, options=options)
    a = w.again(Wishes((drums(Mark(40, 1)),), 90.0))
    a.more(90)
    for lane in PARTS:
        same = all(p is q for p, q in zip(a.plan.lanes[lane].pieces, w.plan.lanes[lane].pieces))
        assert same == (lane != "drums"), lane
    assert before(a, "drums", w.plan.bar_at(40)) == before(w, "drums", w.plan.bar_at(40)) and a.time == w.time


def test_it_follows_the_other_wishes(songs):
    """As told, and in what it plays."""
    w = planned(songs)
    a = w.again(Wishes((Row("who", (Mark(40, ""), Mark(60)), "drums"), key(Mark(30, 3))), 90.0, 1.0))
    a.more(90)
    quiet = range(fell(a, 0)[0], fell(a, 0)[1])
    assert len(quiet) > 16 and not [p for p in a.plan.lanes["drums"].pieces if p.on < quiet.stop and p.on + p.beats > quiet.start]
    assert [(t.row, t.mark) for t in a.plan.told] == [(0, 0), (0, 1), (1, 0)]


def test_with_fewer_songs_from_there_on(songs):
    """If that is asked for too; the walk that it was made from keeps its own."""
    w, wanted = planned(songs), Wishes((key(Mark(40, 4)),), 90.0)
    assert w.again(wanted).options is w.options
    a = w.again(wanted, 1.0)
    a.more(90)
    assert a.options.mix_few == a.plan.options.mix_few == 1 and all(plan.options is a.options for plan in a.plan.lanes.values())
    assert w.options.mix_few == w.plan.options.mix_few == 0
    b = w.again(wanted)
    b.more(90)
    new = [len({p.track_id for p in x.plan.pieces if p.on >= w.plan.bar_at(40)}) for x in (a, b)]
    assert new[0] < new[1]


def test_and_back_again(songs):
    """What is changed and changed back is planned anew all the same, from the same place."""
    w = planned(songs, key(Mark(40, 4)))
    beat = fell(w)[0]
    b = w.again(Wishes((key(Mark(40, 5)),), 90.0))
    b.more(90)
    c = b.again(w.plan.wishes)
    c.more(90)
    for lane in PARTS:
        assert before(c, lane, beat) == before(w, lane, beat)
    assert fell(c)[0] == fell(b)[0] == beat


def test_the_same_change_gives_the_same_walk(songs):
    w, wanted = planned(songs), Wishes((key(Mark(40, 4)),), 90.0)
    a, b = w.again(wanted), w.again(wanted)
    a.more(90)
    while not b.ended:
        b.plan.extend(b.more(9, extend=False))
    assert pieces(a) == pieces(b)


@BOTH
def test_it_still_knows_what_all_lanes_played_last(songs, options):
    """As many of the last pieces as before, however few are left of them."""
    w = planned(songs, options=options)
    a = w.again(Wishes((key(Mark(8, 4)),), 90.0))
    assert 0 < len(a.laid) < w._late.maxlen == a._late.maxlen


@BOTH
def test_from_the_very_start(songs, options):
    """As if it had been asked for at first, but for what is picked by chance."""
    w = planned(songs, options=options)
    a, b = w.again(Wishes((key(Mark(0, 4)),), 90.0)), planned(songs, key(Mark(0, 4)), options=options)
    a.more(90)
    assert [sound(a, lane)[0] for lane in PARTS] == [sound(b, lane)[0] for lane in PARTS] and a.ended


def test_a_lane_that_begins_with_the_others_after_all(songs):
    """Nobody was to play the drums at first; then they are free: they start with the song that the walk starts with."""
    w = planned(songs, Row("who", (Mark(0, ""), Mark(20)), "drums"))
    a = w.again(Wishes((), 90.0))
    a.more(90)
    first = a.plan.lanes["drums"].pieces[0]
    assert first.on == 0 and first.row == a.row and first.source == "drums"


def test_the_beats_are_others_from_there_on(songs):
    """A steady walk that gets a tempo, and one that loses it: it goes on as fast as it is there."""
    w = planned(songs, options=FIXED)
    a = w.again(Wishes((tempo(Mark(40, 100)),), 90.0))
    a.more(90)
    beat = fell(a)[0]
    assert w.plan.grid is None and a.plan.grid[beat] == pytest.approx(beat * w.plan.beat) and a.ended and abs(a.time - 90) < 3
    assert a.plan.when(beat + 4) - a.plan.when(beat) == pytest.approx(4 * 0.6) != pytest.approx(4 * w.plan.beat)
    b = a.again(Wishes((tempo(Mark(40, 100), Mark(60, 100)), key(Mark(60, 3))), 90.0)).again(Wishes((key(Mark(60, 3)),), 90.0))
    b.more(90)
    assert b.plan.when(beat + 4) - b.plan.when(beat) == pytest.approx(4 * w.plan.beat) and b.ended and abs(b.time - 90) < 3


@BOTH
def test_other_beats_before_a_mark(songs, options):
    """It still comes when it should, on another beat; and every piece is as long as its beats."""
    w = planned(songs, tempo(Mark(10, 90)), key(Mark(70, 4)), options=options)
    a = w.again(Wishes((tempo(Mark(10, 90), Mark(25, 140)), key(Mark(70, 4))), 90.0))
    a.more(90)
    assert fell(a, 1)[0] > fell(w, 1)[0] + 10 and [one.at for one in a.plan.told] == pytest.approx([10, 25, 70], abs=1.5)
    assert max(abs(p.length - a.plan.when(p.on + p.beats) + a.plan.when(p.on)) for p in a.plan.pieces) < 1e-6


@pytest.mark.parametrize("t", [24, 34, 47, 67])
@BOTH
def test_a_jump_falls_where_it_was_due(songs, options, t):
    """On the bar nearest to its moment as the walk was, though the beats from there on are not those any more."""
    w = planned(songs, tempo(Mark(10, 95)), options=options)
    a = w.again(Wishes((tempo(Mark(10, 95), Mark(t, 140)),), 90.0))
    a.more(90)
    assert fell(a)[1] == w.plan.bar_at(t)


@BOTH
def test_a_jump_that_is_gone(songs, options):
    """No lane has to stop there any more."""
    w = planned(songs, tempo(Mark(20, 90), Mark(50, 140)), options=options)
    a = w.again(Wishes((tempo(Mark(20, 90)),), 90.0))
    a.more(90)
    assert fell(w)[1] in w.guide.walls and not {wall for wall in a.guide.walls if wall > fell(a)[0]}


def test_its_end_fades_once(songs):
    """What is cut near the end has not begun to fade; the end that comes then does."""
    options = dataclasses.replace(ROOMY, mix_fade=8)
    w = planned(songs, options=options)
    begins, ends = w.plan.fades
    assert ends == w.time and w.plan.beat_at(ends) - w.plan.beat_at(begins) == 8 * BAR
    assert planned(songs, options=dataclasses.replace(ROOMY, mix_fade=0)).plan.fades is None
    late = float(w.plan.when(w.limit - 5 * BAR))
    a = w.again(Wishes((key(Mark(late, 4)),), 90.0))
    assert any(p.fade != (0, 0) for p in w.plan.pieces if p.at < late - 0.1) and all(p.fade == (0, 0) for p in a.plan.pieces)
    a.more(90)
    assert {a.plan.lanes[lane].pieces[-1].fade[1] for lane in PARTS} == {1.0}
    b = w.again(Wishes((drums(Mark(late, 1)),), 90.0))              # (the end is the others', and the drums fade as they do)
    b.more(90)
    share = {p.on + p.beats: p.fade[1] for p in w.plan.pieces if p.fade[1]}
    assert b.limit == w.limit and all(p.fade[1] == pytest.approx(1 - (b.limit - p.on - p.beats) / 32) for p in b.plan.lanes["drums"].pieces
                                      if p.on + p.beats > b.limit - 32) and share


def test_a_piece_that_was_taken_out_stays_out(songs):
    """And one put in the place of another stays in."""
    w = planned(songs)
    out, old = w.plan.lanes["bass"].pieces[1], w.plan.lanes["rest"].pieces[1]
    new = w.another(old)
    assert w.exchange(out) and w.exchange(old, new) and not w.exchange(out)
    a = w.again(Wishes((drums(Mark(60, 1)),), 90.0))
    a.more(90)
    assert out not in a.plan.lanes["bass"].pieces and any(p is new for p in a.plan.lanes["rest"].pieces)
    n = slice(new.on, new.on + new.beats)
    assert (a.carried[n] == np.arange(new.row, new.row + new.beats)).all()


# --- ahead of what is planned -------------------------------------------------------------------------


@pytest.mark.parametrize("options", [ROOMY, FIXED], ids=["following", "steady"])
def test_marks_ahead_are_as_if_they_had_been_there(songs, options):
    rows = (key(Mark(70, 4)), drums(Mark(60, 1), Mark(80, 0)), tempo(Mark(65, 110)))
    w = planned(songs, options=options, upto=15.0)
    assert w.wish(Wishes(rows, 90.0))
    w.more(90)
    whole = planned(songs, *rows, options=options)
    assert [p[:6] for p in pieces(w)] == [p[:6] for p in pieces(whole)] and told(w) == told(whole)
    assert [p[6] for p in pieces(w)] == pytest.approx([p[6] for p in pieces(whole)])


def test_not_where_something_is_planned_already(songs):
    w = planned(songs)
    was = pieces(w)
    assert not w.wish(Wishes((key(Mark(40, 4)),), 90.0)) and w.plan.wishes == Wishes(length=90.0) and pieces(w) == was


def test_an_end_that_has_begun_stays(songs):
    """A tempo asked for in the bars that fade already: too late."""
    w = planned(songs, options=dataclasses.replace(FIXED, mix_fade=8), upto=90.0)
    a = w.again(Wishes((drums(Mark(60, 1)), tempo(Mark(w.time - 0.2, 70))), 90.0))
    a.more(90)
    assert a.limit == w.limit and a.time == w.time and a.ended


# --- a walk that was saved ----------------------------------------------------------------------------


def saved(m, w, without=()):
    """The walk, written to a file and read again."""
    tracks = {int(t): SimpleNamespace(path=f"/m/{t}.flac", label=f"Song {t}", artist="", title=str(t), found=True) for t in m.track_ids}

    class Emb:
        def __contains__(self, _tid):
            return True

        def segment_at(self, tid, t):
            i = int(np.flatnonzero(m.track_ids == tid)[0])
            return int(m.offsets[i] + np.searchsorted(m.times[m.offsets[i]:m.offsets[i + 1]], t, side="right") - 1)
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, tracks)))
    plan, _ = from_recipe(data, Emb(), tracks, SimpleNamespace(has=lambda tid, source: tid not in without))
    return PartsWalk.saved(plan, m, w.options)


@BOTH
def test_a_saved_walk_is_the_one_it_was(songs, options):
    w = planned(songs, key(Mark(40, 4), Mark(70, 2, step=True)), tempo(Mark(20, 100), Mark(50, 80)), options=options)
    s = saved(songs, w)
    assert pieces(s) == pieces(w) and s.ends == w.ends and s.limit == w.limit and s.ended and told(s) == told(w)
    assert (s.sounding == w.sounding[:s.ends["rest"]]).all() and (s.carried == w.carried[:s.ends["rest"]]).all()
    assert (s.playing == w.playing[:s.ends["rest"]]).all()
    assert s.guide.fell.items() >= {40: fell(w)[0], 20: fell(w, 1)[0]}.items() and s.guide.walls == w.guide.walls != set()


def test_it_can_be_planned_again(songs):
    w = planned(songs, key(Mark(40, 4)))
    new = Wishes((key(Mark(40, 4), Mark(60, 1)),), 90.0)
    a, b = saved(songs, w).again(new), w.again(new)
    a.more(90)
    b.more(90)
    assert [p[:6] for p in pieces(a)] == [p[:6] for p in pieces(b)] and a.ended


def test_it_still_says_what_was_not_met(songs):
    """Where it stays as it was."""
    asked = Row("who", (Mark(0, "voice"), Mark(20, "trumpet")), "voice")
    w = planned(songs, asked)
    a = saved(songs, w).again(Wishes((asked, drums(Mark(60, 1))), 90.0))
    a.more(90)
    assert "Trumpet that leads: in no song" in told(w)[1][2] and told(a)[:2] == told(w)


def test_and_goes_on_if_it_had_not_ended(songs):
    w = planned(songs, key(Mark(60, 4)), upto=30.0)
    s = saved(songs, w)
    assert not s.ended and s.seconds == 90 and s.wish(Wishes((key(Mark(70, 4)),), 90.0))
    s.more(90)
    assert s.ended and abs(s.time - 90) < 3
    endless = saved(songs, planned(songs, key(Mark(20, 4)), length=None, upto=30.0))
    assert endless.seconds is None and not endless.ended


def test_solos_are_kept():
    m = with_instruments()
    options = dataclasses.replace(ROOMY, **EVERYONE)
    w = planned(m, Row("who", (Mark(20, "saxophone", along=True), Mark(50)), "voice"), options=options)
    assert w.guide.solos and [who for *_, who in w.plan.solos] == ["saxophone"] * len(w.guide.solos)
    s = saved(m, w)
    assert s.guide.solos == w.guide.solos and s.plan.solos == w.plan.solos
    a = w.again(Wishes((Row("who", (Mark(20, "saxophone", along=True), Mark(35)), "voice"),), 90.0))        # (it ends earlier)
    a.more(90)
    last = [max(end for _, end, _ in walk.plan.solos) for walk in (w, a)]
    assert last[0] > 45 and last[1] == pytest.approx(35, abs=1.5)


def test_a_harmony_that_nobody_plays_is_known(songs):
    """How it went, as the others were chosen beside it."""
    w = planned(songs, Row("who", (Mark(20, ""), Mark(50)), "rest"))
    on = [p.on for p in w.harmony]
    assert on == [0, *np.cumsum([p.beats for p in w.harmony])[:-1]] and len(w.harmony) > len(w.plan.lanes["rest"].pieces)
    a = w.again(Wishes((*w.plan.wishes.rows, key(Mark(60, 4))), 90.0))
    assert [p.on for p in a.harmony] == [at for at in on if at < a.ends["rest"]]


def test_a_saved_walk_whose_harmony_was_not_played(songs):
    """Nobody knows how it went: by what the others played. It goes on, also from a moment before there was any."""
    w = planned(songs, Row("who", (Mark(0, ""), Mark(50)), "rest"))
    s = saved(songs, w)
    assert s.sounding[:8].any()
    a = s.again(Wishes((Row("who", (Mark(0, ""), Mark(30)), "rest"),), 90.0))
    a.more(90)
    assert a.ended and a.plan.lanes["rest"].pieces[0].at == pytest.approx(30, abs=1.5)


def test_a_song_that_is_gone(songs):
    w = planned(songs)
    lost = w.plan.lanes["rest"].pieces[1].track_id
    a = saved(songs, w, without=(lost,)).again(Wishes((drums(Mark(50, 1)),), 90.0))
    a.more(90)
    assert a.ended and lost not in {p.track_id for p in a.plan.pieces if p.at < 50}
    with pytest.raises(ValueError, match="starts with"):
        saved(songs, w, without=(w.plan.track_id,))


# --- what it did, asked or not ------------------------------------------------------------------------


def test_what_it_did(songs):
    w = planned(songs, key(Mark(0, 4)), upto=40.0)
    did, n = w.plan.did, min(w.ends.values()) // BAR
    assert did.keys.shape == (n, 12)
    p = w.plan.lanes["rest"].pieces[1]
    a, b = -(-p.on // BAR), min((p.on + p.beats) // BAR, n)
    whole = [songs.in_key(np.array([p.row]), p.beats, name - p.up)[0] for name in range(12)]
    assert did.keys[a:b].mean(0) == pytest.approx(whole, abs=0.02)
    assert set(did.busy) == set(PARTS) and all(0 <= how <= 1 and a < b for lane in did.busy.values() for a, b, how in lane)
    assert [a for a, *_ in did.busy["bass"]] == [p.at for p in w.plan.lanes["bass"].pieces]


def test_a_handover_tells_nothing():
    w = PartsWalk(material(), 0, HAND)
    w.more(30)
    assert w.plan.did is None and w.plan.told == ()

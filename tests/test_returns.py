"""Sections of a patchwork that come back (`hz441.parts_returns`): with the pieces of their first time, with others near to them, or with
whatever fits. What is written out of the wishes is in `test_sections`."""

import dataclasses
import json

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.lanes import FOUR
from hz441.parts_returns import APART, WORSE
from hz441.parts_walk import BAR, PartsWalk, describe, from_recipe, to_recipe
from hz441.parts_wishes import older
from hz441.wishes import Mark, Row, Wishes

from test_bands import SAX, with_instruments
from test_parts_walk import PATCH, STEADY, check
from test_wished_walks import space_of

ROOMY = dataclasses.replace(PATCH, piece=8.0, mix_keys=2)
FIXED = dataclasses.replace(STEADY, piece=8.0, mix_keys=2)
BOTH = pytest.mark.parametrize("options", [ROOMY, FIXED], ids=["following", "steady"])


def sounding(m, share=0.85, seed=5):
    """What the songs' parts sound in each quarter of a beat: the root, the chord and its fifth; now and then nothing."""
    rng, root = np.random.default_rng(seed), m.chord % 12
    tones = {"bass": [0], "rest": [0, np.where(m.chord >= 12, 3, 4), 7], "voice": [7]}
    return {part: (sum(1 << (root + step) % 12 for step in steps)[:, None] * (rng.random((len(root), 4)) < share)).astype(np.uint16)
            for part, steps in tones.items()}


@pytest.fixture(scope="module")
def songs():
    m = with_instruments()
    return dataclasses.replace(m, rolls=sounding(m))


def letters(text, each=20.0):
    return Row("section", tuple(Mark(each * k, letter) for k, letter in enumerate(text)))


def walk(m, *rows, form="ABAB", back="same", options=ROOMY, length=80.0, upto=None):
    w = PartsWalk(m, 0, options, seconds=length, wishes=Wishes((letters(form), *rows), length, back=back))
    w.more(upto or length or 80)
    return w


def border(w, k):
    """The beat on which section k begins, or the one before it ends."""
    found = w.guide.unfolded.sections
    return w.guide._falls(found[k].start if k < len(found) else found[-1].end)


def of(w, lane, k):
    """What a lane plays in section k: (beats after its start, row, beats, semitones, source)."""
    a, b = border(w, k), border(w, k + 1)
    pieces = w.harmony if lane == "rest" else [p for p in w.laid if p.lane == lane]
    return [(p.on - a, p.row, p.beats, p.up, p.source) for p in sorted(pieces, key=lambda p: p.on) if a <= p.on < b]


def returns(w, *lanes):
    return [p for p in w.laid if p.of >= 0 and (not lanes or p.lane in lanes)]


def first(w, p):
    """The piece of the first time that a piece comes back for, and the row that sounded then."""
    q = next(q for q in w.harmony + w.laid if q.lane == p.lane and q.on <= p.of < q.on + q.beats)
    return q, q.row + p.of - q.on


def here(what, value, lane="", at=45.0, **more):
    """A mark in the return of A alone."""
    return Row(what, (Mark(at, value, here=True, **more),), lane)


# --- the same -----------------------------------------------------------------------------------------


@BOTH
def test_the_same_pieces_come_back(songs, options):
    w = walk(songs, options=options)
    check(songs, w)
    for lane in PARTS:
        assert of(w, lane, 2) == of(w, lane, 0) != of(w, lane, 1) == of(w, lane, 3), lane
    assert all(p.like == 1 for p in returns(w)) and {p.of for p in w.laid if p.on < border(w, 2)} == {-1}
    assert border(w, 3) - border(w, 2) == border(w, 1) and border(w, 4) - border(w, 3) == border(w, 2) - border(w, 1)


def test_they_are_as_loud_and_as_fast(songs):
    w = walk(songs)
    for p in returns(w):
        q, _ = first(w, p)
        if p.of == q.on and p.beats == q.beats:
            assert p.gain_db == pytest.approx(q.gain_db) and p.bend == q.bend and p.length == pytest.approx(q.length, rel=0.01)


@BOTH
def test_the_walk_ends_with_the_whole_return(songs, options):
    """Not at the bar nearest to its length, where that is another."""
    for length in (79.1, 80.0, 80.9):
        w = PartsWalk(songs, 0, options, seconds=length, wishes=Wishes((letters("ABAB"),), length, back="same"))
        w.more(length)
        assert w.ended and w.limit == border(w, 4) == border(w, 3) + border(w, 2) - border(w, 1) and abs(w.plan.length - length) < 2.5


def test_the_tempo_changes_on_the_same_beat(songs):
    """Of a steady walk: as many beats after the section's start as the first time, whatever the clock says."""
    for at in (9.2, 10.3, 11.1, 12.4):
        w = walk(songs, Row("tempo", (Mark(0, 100), Mark(at, 131), Mark(20, 90))), options=FIXED, length=77.0)
        changes = (np.flatnonzero(np.abs(np.diff(np.log(np.diff(w.plan.grid)))) > 1e-3) + 1).tolist()
        a, b = border(w, 1), border(w, 2)
        assert changes == [changes[0], a, b, b + changes[0], b + a], at


def test_a_longer_return_begins_the_first_time_anew(songs):
    w = PartsWalk(songs, 0, FIXED, seconds=100.0, wishes=Wishes((Row("section", (Mark(0, "A"), Mark(20, "B"), Mark(40, "A"))),), 100.0, back="same"))
    w.more(100)
    start, long = border(w, 2), border(w, 1)
    again = [(p.on - start, p.of) for p in w.laid if p.lane == "bass" and p.on >= start]
    assert all(at % long == was for at, was in again) and max(at for at, _ in again) >= 2 * long


def test_a_shorter_return_is_cut(songs):
    w = PartsWalk(songs, 0, FIXED, seconds=60.0, wishes=Wishes((Row("section", (Mark(0, "A"), Mark(20, "B"), Mark(40, "A"), Mark(47, "C"))),), 60.0, back="same"))
    w.more(60)
    short = border(w, 3) - border(w, 2)
    assert short < border(w, 1) and all(p.of < 0 for p in w.laid if p.on >= border(w, 3))
    assert sum(beats for _, _, beats, _, _ in of(w, "drums", 2)) == short and of(w, "drums", 2)[0][1] == of(w, "drums", 0)[0][1]


def test_a_walk_without_an_end_comes_back_once(songs):
    """Then it goes on elsewhere."""
    w = walk(songs, form="ABA", length=None, upto=100)
    start, long = border(w, 2), border(w, 1)
    late = [p for p in w.laid if p.on >= start + long]
    assert of(w, "bass", 0)[0][1:] == next(x for x in [(p.row, p.beats, p.up, p.source) for p in w.laid if p.lane == "bass" and p.on == start])
    assert late and all(p.of < 0 for p in late)


def test_the_same_however_it_is_grown(songs):
    a, b = walk(songs, back="variation"), walk(songs, back="variation", upto=5.0)
    while not b.ended:
        b.more(7.0)
    assert [(p.lane, p.on, p.row, p.up, p.of) for p in a.plan.pieces] == [(p.lane, p.on, p.row, p.up, p.of) for p in b.plan.pieces]


# --- near to it ---------------------------------------------------------------------------------------


@BOTH
def test_a_variation_is_from_the_same_song(songs, options):
    """Another place of it, that has not been played, and near enough; or else what there was."""
    w = walk(songs, back="variation", options=options)
    check(songs, w)
    varied = 0
    for p in returns(w):
        q, row = first(w, p)
        assert p.track_id == q.track_id and p.source == q.source
        if p.row != row:
            varied += 1
            assert not set(range(p.row, p.row + p.beats)) & {r for x in w.laid if x.lane == p.lane and x.on < p.on for r in range(x.row, x.row + x.beats)}
            assert np.isnan(p.like) if p.lane == "drums" else FOUR[p.lane].alike <= p.like <= 1
    assert varied > 5 and {p.lane for p in returns(w)} == set(PARTS)


@BOTH
def test_a_relative_is_from_another_song(songs, options):
    w = walk(songs, back="relative", options=options)
    check(songs, w)
    others = [p for p in returns(w) if p.track_id != first(w, p)[0].track_id]
    assert len(others) > 5 and all(p.row == first(w, p)[1] for p in returns(w) if p not in others)
    assert {p.lane for p in others} >= {"rest", "bass"}


def test_new_pieces_under_the_same_marks(songs):
    w = walk(songs, Row("loudness", (Mark(20, -6),)), back="new")
    assert not returns(w) and [t.mark for t in w.plan.told if t.row == 1] == [0, 1, 2]
    loud = {k: np.mean([p.gain_db for p in w.laid if p.lane == "bass" and border(w, k) <= p.on < border(w, k + 1)]) for k in range(4)}
    assert loud[1] < loud[0] - 3 and loud[3] < loud[2] - 3


def test_how_alike_is_said(songs):
    """As much as by hand."""
    w = walk(songs, back="variation")
    for p in returns(w, "bass", "rest", "voice"):
        q, row = first(w, p)
        a, b = (np.stack([(songs.rolls[p.source][r:r + p.beats].astype(int) >> c & 1) for c in range(12)]) for r in (row, p.row))
        a, b = np.roll(a, q.up, 0), np.roll(b, p.up, 0)
        assert p.like == pytest.approx(2 * (a & b).sum() / (a.sum() + b.sum()))


def test_what_is_not_near_enough_is_no_return():
    """Songs whose parts never play the same twice."""
    m = with_instruments()
    noise = {part: np.bitwise_and.reduce(np.random.default_rng(k).integers(0, 4096, (3, len(m.times), 4))).astype(np.uint16)
             for k, part in enumerate(("bass", "rest", "voice"))}
    w = walk(dataclasses.replace(m, rolls=noise), back="variation")
    assert returns(w, "bass", "voice", "rest") and all(p.row == first(w, p)[1] and p.like == 1 for p in returns(w, "bass", "voice", "rest"))


def test_drums_of_another_groove_are_no_return(songs):
    far = dataclasses.replace(songs, groove=np.random.default_rng(1).normal(0, 2, (len(songs.times), 3)))
    assert all(p.row == first(w, p)[1] for w in [walk(far, back="variation")] for p in returns(w, "drums"))
    w = walk(songs, back="variation")
    assert all(songs.groove_apart(first(w, p)[1], np.array([p.row]), p.beats)[0] <= APART for p in returns(w, "drums"))


def test_a_near_bass_has_to_fit_nearly_as_well(songs):
    """As the first one would, played again over the harmony that there is now."""
    for back in ("variation", "relative"):
        w = walk(songs, back=back)
        for p in returns(w, "bass", "voice"):
            q, row = first(w, p)
            chords = w.sounding[p.on:p.on + p.beats]
            if abs(np.log2(songs.ends[row + p.beats - 1] - songs.times[row]) - np.log2(p.length)) < np.log2(1 + w.options.mix_stretch):
                assert 1 - p.distance >= w._agrees(row, q.up, chords) - WORSE - 1e-6


# --- when something else is asked for -----------------------------------------------------------------


def test_the_bass_does_not_come_back_without_the_harmony(songs):
    """The pianos of some songs are asked for, in the return alone: so it is another harmony, and other lanes with it. But the drums."""
    w = walk(songs, here("who", "piano", "rest", 40.0))
    a, b = border(w, 2), border(w, 3)
    there = [p for p in w.laid if a <= p.on < b]
    assert {p.source for p in there if p.lane == "rest"} == {"piano"}
    assert all((p.of >= 0) == (p.lane == "drums") for p in there) and all(p.of >= 0 for p in w.laid if p.on >= b)


@pytest.mark.parametrize("row", [here("busy", 1.0, "bass", 40.0), here("who", "", "bass", 40.0)], ids=["busier", "nobody"])
def test_one_lane_is_asked_for_something_else(songs, row):
    w = walk(songs, row)
    a, b = border(w, 2), border(w, 3)
    there = {lane: [p for p in w.laid if p.lane == lane and a <= p.on < b] for lane in PARTS}
    assert all(p.of < 0 for p in there["bass"]) and all(p.of >= 0 for lane in PARTS if lane != "bass" for p in there[lane])
    assert bool(there["bass"]) == (row.what == "busy")


def test_what_gives_what_is_asked_comes_back_all_the_same(songs):
    """The voice is asked for, and it was a voice."""
    w = walk(songs, here("who", "voice", "voice", 40.0))
    assert of(w, "voice", 2) == of(w, "voice", 0)


def test_from_a_mark_inside_the_return_on(songs):
    """Until then it comes back."""
    w = walk(songs, here("busy", 1.0, "bass", 50.0), options=dataclasses.replace(ROOMY, piece=4.0))
    beat = w.guide.beat_of(1, 0)
    assert border(w, 2) < beat < border(w, 3)
    there = [p for p in w.laid if p.lane == "bass" and border(w, 2) <= p.on < border(w, 3)]
    assert {p.of >= 0 for p in there if p.on < beat} == {True} and {p.of >= 0 for p in there if p.on >= beat} == {False}


@BOTH
def test_another_key_takes_the_pieces_along(songs, options):
    """Two semitones up, everybody; if it is far, other pieces are chosen."""
    for step, back in ((2, True), (5, False)):
        w = walk(songs, Row("key", (Mark(0, 3), Mark(40, (3 + step) % 12, here=True))), options=options)
        for lane in ("bass", "rest", "voice"):
            there, then = of(w, lane, 2), of(w, lane, 0)
            assert ([x[:3] for x in there] == [x[:3] for x in then]) is back
            if back:
                assert [x[3] for x in there] == [x[3] + 2 for x in then]
        assert [x[:4] for x in of(w, "drums", 2)] == [x[:4] for x in of(w, "drums", 0)]


def test_nobody_comes_back_as_nobody(songs):
    """Whether nobody was asked for, or nobody could play."""
    w = walk(songs, Row("who", (Mark(0, ""), Mark(20)), "voice"))
    assert not of(w, "voice", 0) and not of(w, "voice", 2) and of(w, "voice", 1)
    w = walk(songs, Row("who", (Mark(0, ""), Mark(40, here=True)), "voice"))
    assert not of(w, "voice", 0) and of(w, "voice", 2)


def test_who_was_missing_is_missing_again(songs):
    """And it is said for both."""
    w = walk(songs, Row("who", (Mark(0, "voice"), Mark(20, "trumpet"), Mark(40, "voice")), "voice"))
    row = w.guide.wishes.row("who", "voice")
    whys = {row.marks[t.mark].at: t.why for t in w.plan.told if t.row == 1}
    assert "trumpet" in whys[20].lower() and whys[60] == whys[20] and not whys[0]


def test_the_harmony_comes_back_unheard(songs):
    w = walk(songs, Row("who", (Mark(0, ""), Mark(20)), "rest"))
    assert of(w, "rest", 2) == of(w, "rest", 0) and not any(p.lane == "rest" and p.on < border(w, 1) for p in w.laid)
    assert of(w, "bass", 2) == of(w, "bass", 0)


def test_a_solo_comes_back(songs):
    """The harmony of a song in which the saxophone leads; the tune rests over it both times."""
    solo = Row("who", (Mark(0), Mark(20, "saxophone", along=True), Mark(40)), "voice")
    for back in ("same", "variation"):
        w = walk(songs, solo, back=back)
        a, b = border(w, 1), border(w, 3)
        assert w.guide.solo(a) and w.guide.solo(b) and not of(w, "voice", 1) and not of(w, "voice", 3)
        assert all(SAX[songs.song[row]] and songs.leading(np.array([row]), beats, "saxophone")[0] >= 0.5 for _, row, beats, _, _ in of(w, "rest", 3))


def test_what_was_asked_for_the_first_time_only(songs):
    """There the drums were to be busy; in the return nothing is asked of them, so what they had then is no answer."""
    w = walk(songs, Row("busy", (Mark(0, 0.9, here=True),), "drums"))
    assert not [p for p in returns(w, "drums") if p.on < border(w, 3)] and returns(w, "bass")


# --- its tempo ----------------------------------------------------------------------------------------


def test_the_walk_goes_back_to_the_tempo_that_a_section_had(songs):
    """B is much faster. A asks for none, but it had one: and where that is too far to be stretched to, nobody plays across."""
    for options in (ROOMY, FIXED):
        w = walk(songs, Row("tempo", (Mark(20, 170), Mark(40))), options=options)
        paces = [w._pace(border(w, k), border(w, k + 1) - border(w, k)) for k in range(4)]
        assert paces[1] < 0.85 * paces[0] and paces[2] == pytest.approx(paces[0], rel=0.01) and paces[3] == pytest.approx(paces[1], rel=0.01)
        check(songs, w)
        assert border(w, 2) in w.guide.walls and all(of(w, lane, 2) == of(w, lane, 0) for lane in PARTS)


def test_what_cannot_be_stretched_is_not_played_again(songs):
    """The beat is steady, and the return is asked to be much faster: it is said why nothing comes back."""
    w = walk(songs, Row("tempo", (Mark(0, 110), Mark(40, 170, here=True))), options=FIXED)
    assert not any(p.of >= 0 for p in w.laid if border(w, 2) <= p.on < border(w, 3) and p.lane != "drums")
    whys = {t.mark: t.why for t in w.plan.told if t.row == 0}
    assert "stretched" in whys[2] and not whys[0] and not whys[1] and not whys[3]


# --- how much comes back ------------------------------------------------------------------------------


def test_how_much_of_the_notes_comes_back(songs):
    found = {}
    for back in ("same", "variation", "relative", "new"):
        w = walk(songs, back=back, options=dataclasses.replace(ROOMY, seed=1))
        shares, bars = w.plan.did.back, border(w, 2) // BAR
        assert np.isnan(shares[:bars]).all() and np.isfinite(shares[bars:]).all() and len(shares) == min(w.ends.values()) // BAR
        found[back] = shares[bars:].mean()
    assert found["same"] == 1 > found["variation"] > found["new"] and found["relative"] > found["new"]


def test_nothing_comes_back_without_sections(songs):
    w = PartsWalk(songs, 0, ROOMY, seconds=40.0)
    w.more(40)
    assert np.isnan(w.plan.did.back).all() and not returns(w)


def test_by_hand(songs):
    """The notes of one bar of a return and of the first time, those of all lanes together."""
    w = walk(songs, back="new")
    bar = border(w, 2) // BAR + 2
    then = bar - border(w, 2) // BAR
    both = each = 0
    for lane in ("bass", "rest", "voice"):
        seen = []
        for at in (bar * BAR, then * BAR):
            p = next((p for p in w.laid if p.lane == lane and p.on <= at < p.on + p.beats), None)
            bits = set() if p is None else {(k, (c + p.up) % 12) for k, mask in enumerate(
                songs.rolls[p.source][p.row + at - p.on:p.row + at - p.on + BAR].ravel().tolist()) for c in range(12) if mask >> c & 1}
            seen.append(bits)
        both, each = both + len(seen[0] & seen[1]), each + len(seen[0]) + len(seen[1])
    assert w.plan.did.back[bar] == pytest.approx(2 * both / each)


def test_the_text_says_what_comes_back(songs):
    for back, how in (("variation", "like"), ("same", "as")):
        w = walk(songs, back=back)
        lines = describe(w.plan, str).splitlines()[1:]
        for p, line in zip(w.plan.pieces, lines, strict=True):
            t = w.plan.when(max(p.of, 0))
            said = "as" if p.like == 1 else "like"
            assert line.endswith(f"   {said} at {int(t // 60)}:{int(t % 60):02d}") if p.of >= 0 else " at " not in line
        assert any(f"   {how} at 0:" in line for line in lines)


# --- planned again, and saved -------------------------------------------------------------------------


@BOTH
def test_another_way_to_come_back(songs, options):
    """What was there the first time stays."""
    w = walk(songs, options=options)
    other = dataclasses.replace(w.plan.wishes, back="variation")
    cut = older(w.plan, other)
    assert cut == dict.fromkeys(PARTS, border(w, 2))
    v = w.again(other)
    v.more(80)
    assert all(of(v, lane, k) == of(w, lane, k) for lane in PARTS for k in (0, 1)) and any(of(v, lane, 2) != of(w, lane, 2) for lane in PARTS)
    assert not older(v.plan, other) and v.plan.wishes.back == "variation"


@BOTH
def test_a_mark_of_the_first_time_changes_the_returns(songs, options):
    w = walk(songs, options=dataclasses.replace(options, seed=1))
    louder = w.plan.wishes.put(Row("busy", (Mark(20, 1.0),), "drums"))
    assert older(w.plan, louder) == {"drums": border(w, 1)}
    v = w.again(louder)
    v.more(80)
    assert of(v, "drums", 3) == of(v, "drums", 1) != of(w, "drums", 1) and of(v, "drums", 2) == of(v, "drums", 0)
    assert all(of(v, lane, k) == of(w, lane, k) for lane in PARTS if lane != "drums" for k in range(4))


def test_a_mark_here_only_changes_one_return(songs):
    w = walk(songs)
    assert older(w.plan, w.plan.wishes.put(here("busy", 1.0, "drums", 40.0))) == {"drums": border(w, 2)}


@BOTH
def test_sections_put_into_a_walk_that_plays(songs, options):
    """What it has played is the first time of A and B."""
    w = PartsWalk(songs, 0, options, seconds=80.0)
    w.more(80)
    v = w.again(Wishes((letters("ABAB"),), 80.0, back="same"))
    v.more(80)
    check(songs, v)
    kept = [(p.lane, p.on, p.row) for p in w.laid if p.on + p.beats <= border(v, 1)]
    assert kept and set(kept) <= {(p.lane, p.on, p.row) for p in v.laid}
    assert all(of(v, lane, k + 2) == of(v, lane, k) for lane in PARTS for k in (0, 1))


def test_saved_and_read_again(songs):
    w = walk(songs, back="variation", upto=50.0)
    space = space_of(songs)
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, space[1])))
    plan, _ = from_recipe(data, *space)
    assert [(p.on, p.of) for p in plan.pieces] == [(p.on, p.of) for p in w.plan.pieces] and plan.wishes == w.plan.wishes
    assert [p.like for p in plan.pieces] == pytest.approx([p.like for p in w.plan.pieces], nan_ok=True)
    again = PartsWalk.saved(plan, songs, w.options)
    assert np.array_equal(again.plan.did.back, w.plan.did.back, equal_nan=True) and [border(again, k) for k in range(3)] == [border(w, k) for k in range(3)]
    again.more(80)
    assert again.ended and any(p.of >= 0 for p in again.laid if p.on >= border(again, 3))


def test_saved_and_its_first_song_is_gone(songs):
    """Nobody plays the harmony where the section began: when it comes back, whatever fits is played there, and what is known of the rest
    comes back."""
    w = walk(songs, upto=50.0)
    space = space_of(songs)
    plan, _ = from_recipe(json.loads(json.dumps(to_recipe(w.plan, w.options, space[1]))), *space)
    gone = plan.lanes["rest"].pieces.pop(1)
    b = PartsWalk.saved(plan, songs, w.options).again(Wishes((letters("ABAB"), Row("key", (Mark(40, 3),))), 80.0, back="same"))
    b.more(80)
    where = [p for p in b.harmony if border(b, 2) + gone.on <= p.on < border(b, 2) + gone.on + gone.beats]
    assert b.ended and where and all(p.of < 0 for p in where) and any(p.of >= 0 for p in b.harmony)

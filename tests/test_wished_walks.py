"""Patchworks that go by wishes (`hz441.parts_wishes`, M57): when marks fall, the key, the tempo, and what is told of them. Who plays is
in `test_wished_players`, how loud and how busy in `test_wished_loudness`."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.parts_walk import BAR, PartsPlan, PartsWalk, Recorded, copied, from_recipe, to_recipe
from hz441.parts_wishes import IN_KEY
from hz441.wishes import Mark, Row, Wishes

from test_bands import with_instruments
from test_parts_walk import BEATS, HAND, PATCH, SONGS, STEADY, check, material

ROOMY = dataclasses.replace(PATCH, piece=8.0, mix_keys=2)          # pieces of four bars, those of the harmony of eight


@pytest.fixture(scope="module")
def songs():
    return material()


def wished(m, *rows, seconds=90, options=ROOMY, length=None, row=0, follow=0.5, more=None):
    w = PartsWalk(m, row, options, seconds=length, wishes=Wishes(rows, length, follow))
    w.more(more or length or seconds)
    return w


def key(*marks):
    return Row("key", marks)


def tempo(*marks):
    return Row("tempo", marks)


def pieces(w):
    return [(p.lane, p.on, p.row, p.beats, p.up, p.source, p.gain_db, p.turn, p.fade) for p in w.plan.pieces]


def cuts(w, lane):
    """The beats on which its pieces start."""
    return [p.on for p in w.plan.lanes[lane].pieces]


def fell(w, row=0):
    """{mark: the beat on which it fell}."""
    return {told.mark: w.plan.beat_at(told.at) for told in w.plan.told if told.row == row}


# --- without wishes -----------------------------------------------------------------------------------


NOTHING = [Row("key", (Mark(0), Mark(20))), Row("tempo", (Mark(9),)), Row("who", (Mark(5),), "voice"), Row("busy", (Mark(9),), "bass"),
           Row("loudness", (Mark(3),))]


@pytest.mark.parametrize("options", [ROOMY, HAND], ids=["patchwork", "handover"])
def test_marks_that_ask_for_nothing_change_nothing(songs, options):
    assert pieces(wished(songs, *NOTHING, options=options)) == pieces(wished(songs, options=options))


def test_a_handover_has_none(songs):
    w = wished(songs, key(Mark(0, 3)), Row("who", (Mark(0, ""),), "voice"), options=HAND)
    assert pieces(w) == pieces(wished(songs, options=HAND)) and not w.plan.wishes and not w.plan.told


# --- when ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("options", [ROOMY, STEADY], ids=["following", "steady"])
def test_all_lanes_change_where_a_mark_falls(songs, options):
    """On the bar nearest to it, and at once in every lane that it is for."""
    for at in (17.0, 33.3, 50.0):
        w = wished(songs, Row("loudness", (Mark(at, -3),)), options=options)
        check(songs, w)
        beat = fell(w)[0]
        assert beat % BAR == 0 and abs(w.plan.when(beat) - at) <= BAR / 2 * 0.75
        assert all(beat in cuts(w, part) for part in PARTS)


def test_only_the_lanes_that_it_is_for(songs):
    """Pieces of the others play on over it."""
    plain = wished(songs)
    beat = next(beat for beat in range(80, 140, BAR) if beat not in cuts(plain, "drums"))
    w = wished(songs, Row("busy", (Mark(plain.plan.when(beat), 0.5),), "bass"))
    assert beat in cuts(w, "bass") and [p.row for p in w.plan.lanes["drums"].pieces] == [p.row for p in plain.plan.lanes["drums"].pieces]


def test_nobody_waits_for_a_harmony_that_changes_soon(songs):
    """Where the beats are its own, the others can be planned no further than it is; where they are steady, their first pieces stay."""
    for options in (ROOMY, STEADY):
        options = dataclasses.replace(options, piece=8.0)
        plain, w = wished(songs, options=options, seconds=30), wished(songs, key(Mark(4, 2)), options=options, seconds=30)
        beat, first = fell(w)[0], [w.plan.lanes[part].pieces[0].beats for part in PARTS]
        check(songs, w)
        assert beat == 8 and w.plan.lanes["rest"].pieces[0].beats == 8
        if options.mix_steady:
            assert [n for n, part in zip(first, PARTS) if part != "rest"] == [
                plain.plan.lanes[part].pieces[0].beats for part in PARTS if part != "rest"] and max(first) > 8


def test_two_pieces_of_like_length_before_a_mark(songs):
    """Rather than one, and a stump of a bar."""
    unit = 16
    w = wished(songs, Row("busy", (Mark(PartsWalk(songs, 0, STEADY).plan.beat * (24 + unit + BAR), 0.5),), "bass"),
               options=dataclasses.replace(STEADY, piece=8.0, mix_fit=False))
    starts = cuts(w, "bass")
    assert w.unit == unit and starts[:4] == [0, 24, 36, 44]


def test_marks_of_one_moment_fall_together(songs):
    """Whatever lanes they are for: where the harmony got to decides."""
    for at in (21.0, 30.7, 44.4):
        w = wished(songs, key(Mark(at, 5)), Row("busy", (Mark(at, 0.5),), "bass"), Row("loudness", (Mark(at, -4),), "drums"))
        assert fell(w, 0) == fell(w, 1) == fell(w, 2) and all(fell(w)[0] in cuts(w, part) for part in ("bass", "drums", "rest"))


def test_the_chosen_harmony_says_where_a_mark_falls():
    """What comes is slower or faster than what was: as its beats are known before its end, a mark is no more than half a bar off."""
    m = material(seed=3)
    wild = dataclasses.replace(ROOMY, piece=16.0, mix_stretch=0.3)
    off, slowest = [], BAR * m.durations.max()
    for seed in range(6):
        w = wished(m, key(Mark(47, 2)), seconds=60, options=dataclasses.replace(wild, seed=seed))
        off.append(abs(w.plan.told[0].at - 47))
    assert max(off) < slowest / 2 + 0.1


def test_a_mark_at_the_start(songs):
    w = wished(songs, key(Mark(0, 3)), Row("loudness", (Mark(0.4, -5),)))
    assert fell(w, 0) == fell(w, 1) == {0: 0} and w.plan.lanes["bass"].pieces[0].gain_db == pytest.approx(-5)


def test_the_same_however_it_is_grown(songs):
    rows = (key(Mark(0, -2, step=True), Mark(20, 3, step=True), Mark(41, 0)), tempo(Mark(10, 110, glide=True), Mark(60, 125)),
            Row("who", (Mark(30, ""), Mark(40)), "voice"))
    for options in (ROOMY, STEADY):
        once = wished(songs, *rows, options=options, seconds=80)
        steps = PartsWalk(songs, 0, options, wishes=Wishes(rows))
        while steps.time < 80:
            steps.plan.extend(steps.more(7, extend=False))
        end = min(once.time, steps.time)
        assert [p for p in pieces(once) if p[1] + p[3] <= once.plan.beat_at(end)] == [
            p for p in pieces(steps) if p[1] + p[3] <= steps.plan.beat_at(end)]


# --- the key ------------------------------------------------------------------------------------------


def in_key(w, name, a, b):
    """The share of the harmony's chords in a key, from the walk's beat a to b."""
    chords = w.sounding[a:b]
    return float((chords @ IN_KEY[:, name]).sum() / chords.sum())


def test_six_triads_of_a_key():
    names = ["C", "D♭", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
    assert {(names * 2)[c] + "m" * (c > 11) for c in np.flatnonzero(IN_KEY[:, 0]).tolist()} == {"C", "F", "G", "Dm", "Em", "Am"}
    assert (IN_KEY.sum(0) == 6).all() and not IN_KEY[24].any()


OWN = 11            # the key of the first song, in which a walk would stay: the songs never leave theirs, and agree fully or not at all


@pytest.mark.parametrize("wanted", [0, 4, 9])
def test_the_harmony_goes_to_the_key(songs, wanted):
    w, plain = wished(songs, key(Mark(30, wanted)), follow=1), wished(songs)
    a = fell(w)[0]
    check(songs, w)
    assert in_key(w, wanted, a, a + 100) > in_key(plain, wanted, a, a + 100) + 0.2


def test_steps_count_from_the_key_before(songs):
    """From the mark before, or from the key in which the walk was."""
    w = wished(songs, key(Mark(30, 7, step=True), Mark(60, -5, step=True), Mark(80)), seconds=95, follow=1)
    a, b, c = fell(w).values()
    fifth, second = (OWN + 7) % 12, (OWN + 2) % 12
    assert in_key(w, OWN, 0, a) > 0.8 > in_key(w, OWN, b, c)
    assert [w.guide.key(beat, 16)("rest", np.array([320]), 1) for beat in (a, b)] == [
        0.8 * songs.in_key(np.array([320]), 16, name - 1) for name in (fifth, second)] and w.guide.key(c, 16) is None


def test_a_step_from_a_free_mark_counts_from_what_was_played(songs):
    w = wished(songs, key(Mark(0, 4), Mark(30), Mark(50, 2, step=True)), seconds=70)
    b, c = fell(w)[1], fell(w)[2]
    was = int((w.sounding[max(0, c - 64):c] @ IN_KEY).sum(0).argmax())
    assert c > b and w.guide.key(c, 16)("rest", np.array([0]), 0) == w.guide.strength * 0.4 * songs.in_key(np.array([0]), 16, was + 2)


@pytest.mark.parametrize("follow, near", [(0, False), (1, True)])
def test_how_much_a_wish_counts(songs, follow, near):
    """Not at all, or more than what fits."""
    w = wished(songs, key(Mark(8, 6)), follow=follow, seconds=60)
    a = fell(w)[0]
    assert (in_key(w, 6, a, a + 64) > 0.8) is near


# --- the tempo ----------------------------------------------------------------------------------------


def bpm(w, beat, beats=8):
    return 60 * beats / (w.plan.when(beat + beats) - w.plan.when(beat))


def test_the_songs_go_towards_a_tempo(songs):
    """In a walk that takes its beats from the harmony, no song is bent: they are chosen."""
    for asked in (105, 136):
        w = wished(songs, tempo(Mark(0, 120, glide=True), Mark(80, asked)), seconds=100)
        check(songs, w)
        assert bpm(w, w.plan.beat_at(85)) == pytest.approx(asked, rel=0.05)
        assert all(p.source_length == pytest.approx(p.length) for p in w.plan.lanes["rest"].pieces)


def test_a_tempo_that_is_too_far_is_jumped_to(songs):
    """No lane plays across: all of them begin anew there."""
    m, slow = songs, dataclasses.replace(ROOMY, mix_stretch=0.04)
    at_first = 60 / float(np.median(m.durations[:BEATS]))
    asked = 105 if at_first > 120 else 135
    w = wished(m, tempo(Mark(40, asked)), options=slow, seconds=80)
    check(m, w)
    beat = fell(w)[0]
    assert w.guide.walls == {beat} and all(beat in cuts(w, part) for part in PARTS)
    assert bpm(w, beat) == pytest.approx(asked, rel=0.06) and abs(np.log2(bpm(w, beat - 8) / asked)) > np.log2(1.04)


def test_a_tempo_within_reach_is_no_wall(songs):
    own = 60 / PartsWalk(songs, 0, ROOMY).plan.beat
    w = wished(songs, tempo(Mark(30, own * 1.02)), options=dataclasses.replace(ROOMY, mix_stretch=0.1))
    assert not w.guide.walls


def test_a_tempo_that_no_song_meets_is_no_wall(songs):
    """Nor what comes nearest to it: the walk goes on at the tempo it had, and nothing has to end for that."""
    w = wished(songs, tempo(Mark(30, 60)), options=dataclasses.replace(ROOMY, mix_stretch=0.12), length=70)
    check(songs, w)
    beat = fell(w)[0]
    assert abs(np.log2(bpm(w, beat) / bpm(w, beat - 8))) < np.log2(1.12) and beat in cuts(w, "rest")
    assert not w.guide.walls


def test_a_steady_walk_does_as_it_is_told(songs):
    w = wished(songs, tempo(Mark(0, 110), Mark(30, 120, glide=True), Mark(60, 130)), options=STEADY)
    check(songs, w)
    assert bpm(w, 0) == pytest.approx(110) == bpm(w, 40)
    at = [w.plan.beat_at(t) for t in (30.5, 45, 70)]
    assert [bpm(w, beat) for beat in at] == pytest.approx([120.3, 125, 130], rel=0.01)


def test_a_steady_walk_that_is_free_keeps_its_tempo(songs):
    own = PartsWalk(songs, 0, STEADY).plan.beat
    w = wished(songs, tempo(Mark(20, 130), Mark(40)), options=STEADY)
    assert bpm(w, 0) == pytest.approx(60 / own) and bpm(w, w.plan.beat_at(60)) == pytest.approx(130)


def test_a_steady_walk_jumps_too(songs):
    w = wished(songs, tempo(Mark(0, 105), Mark(30, 135)), options=dataclasses.replace(STEADY, mix_stretch=0.05))
    check(songs, w)
    beat = fell(w)[1]
    assert w.guide.walls == {beat} and all(beat in cuts(w, part) for part in PARTS)


def test_a_steep_glide_has_short_pieces(songs):
    """Each is stretched as a whole, so within it the walk's beats have to be near enough to each other."""
    narrow = dataclasses.replace(STEADY, piece=8.0, mix_stretch=0.05)
    w = wished(songs, tempo(Mark(0, 105, glide=True), Mark(30, 135)), options=narrow, seconds=60)
    for p in w.plan.pieces:
        bars = np.diff(p.laid[::BAR])
        assert bars.max() / bars.min() <= 1.05 ** 2 + 1e-3
    assert max(p.beats for p in w.plan.lanes["rest"].pieces if p.at < 25) < 32 <= max(p.beats for p in w.plan.lanes["rest"].pieces)


@pytest.mark.parametrize("options", [ROOMY, STEADY], ids=["following", "steady"])
def test_no_faster_than_songs_can_play(songs, options):
    """As fast as five of them can, and it is told."""
    w = wished(songs, tempo(Mark(20, 240)), options=options)
    fastest = np.sort([60 / songs.durations[k * BEATS:(k + 1) * BEATS].mean() for k in range(SONGS)])[::-1]
    got = bpm(w, w.plan.beat_at(60))
    assert not w.ended and fastest[8] * 0.95 < got < fastest[0] * 1.1 * (1 + options.mix_stretch)
    assert "nearest" in w.plan.told[0].why


@pytest.mark.parametrize("options", [ROOMY, STEADY], ids=["following", "steady"])
def test_its_length_is_kept(songs, options):
    for seconds in (45, 80):
        w = wished(songs, tempo(Mark(0, 105, glide=True), Mark(seconds, 135)), key(Mark(30, 2)), options=options, length=seconds, more=500)
        check(songs, w)
        assert w.ended and not w.short and abs(w.plan.length - seconds) < BAR * 0.6
        assert {lane.pieces[-1].on + lane.pieces[-1].beats for lane in w.plan.lanes.values()} == {w.limit}


@pytest.mark.parametrize("before, after", [(100, 135), (135, 100)])
def test_its_length_is_kept_with_another_tempo_near_its_end(songs, before, after):
    """Where it ends is decided a while before."""
    for at in (44, 46, 50, 52):
        w = wished(songs, tempo(Mark(0, before), Mark(at, after)), length=60, more=500, options=dataclasses.replace(ROOMY, mix_fade=4))
        assert abs(w.plan.length - 60) < 2, at


def test_it_fades_over_all_its_last_bars(songs):
    """Wherever marks fall: the harmony goes on a little further before one, and must not go on into the fade."""
    for seconds in range(40, 64, 2):
        w = wished(songs, key(*(Mark(k * 5.3, k % 12) for k in range(13))), length=seconds, more=500, options=dataclasses.replace(
            ROOMY, mix_fade=4, mix_stretch=0.3))
        assert w.fading == w.fade_out == 4 * BAR, seconds


# --- what came of it ----------------------------------------------------------------------------------


def test_what_is_told(songs):
    """Only of the marks that the walk has got to; and why one was not met."""
    w = PartsWalk(songs, 0, ROOMY, wishes=Wishes((key(Mark(0, 5), Mark(25), Mark(70, 0)),), follow=0))
    w.more(40)
    first, free = w.plan.told
    assert (first.row, first.mark, first.at) == (0, 0, 0) and "in this key" in first.why and (free.mark, free.why) == (1, "")
    w.more(60)
    assert [told.mark for told in w.plan.told] == [0, 1, 2]


def test_two_marks_on_one_bar(songs):
    w = wished(songs, Row("loudness", (Mark(20, -3), Mark(20.3, -9), Mark(50, 0))))
    assert [bool(told.why) for told in w.plan.told] == [True, False, False] and "same bar" in w.plan.told[0].why
    assert w.guide.wished_db("bass", fell(w)[1], 16) == -9


def test_told_again_after_an_exchange(songs):
    """Another harmony in the place of one may be in the key, or not."""
    w = wished(songs, key(Mark(20, OWN)), seconds=60)
    before = w.plan.told
    w.sounding[fell(w)[0]:] = np.eye(25, dtype=np.float32)[0]        # (C alone: not in B)
    w.judge()
    assert before[0].why == "" and "0 %" in w.plan.told[0].why


def test_another_piece_goes_by_the_wishes_too(songs):
    w = wished(songs, key(Mark(0, 6)), follow=1)
    old = w.plan.lanes["rest"].pieces[2]
    for seed in range(4):
        w.options = dataclasses.replace(w.options, seed=seed)
        new = w.another(old)
        assert songs.in_key(np.array([new.row]), new.beats, 6 - new.up)[0] > 0.75


def test_a_tempo_falls_where_the_beat_changes():
    """Where the beat is steady: also if the bar in which the mark lies would end sooner at the new tempo than at the old."""
    m = material(seed=3)
    for at in np.arange(20, 23, 0.25).tolist():
        w = wished(m, tempo(Mark(0, 100), Mark(at, 160), Mark(at + 20, 80)), options=dataclasses.replace(STEADY, piece=8.0), length=60)
        changes = np.flatnonzero(np.abs(np.diff(np.log(np.diff(w.plan.grid)))) > 1e-3) + 1
        assert [fell(w)[k] for k in (1, 2)] == changes.tolist()


# --- recipes ------------------------------------------------------------------------------------------


def space_of(m):
    def segment_at(t, at):
        a = (t - 100) * BEATS
        return int(a + np.searchsorted(m.times[a:a + BEATS], at, side="right") - 1)

    class Space:
        def __contains__(self, t):
            return t in m.track_ids
    Space.segment_at = staticmethod(segment_at)
    tracks = {int(t): SimpleNamespace(path=f"/music/{t}.flac", label=f"song {t}") for t in m.track_ids}
    return Space(), tracks, SimpleNamespace(has=lambda t, source: True)


def test_the_marks_are_in_the_recipe(songs):
    """And what came of them, and how loudness glides within a piece."""
    w = wished(songs, key(Mark(0, 6), Mark(30, 2, step=True)), Row("loudness", (Mark(0, 0, glide=True), Mark(40, -12))), length=60, more=500)
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, space_of(songs)[1], "all")))
    plan, missing = from_recipe(data, *space_of(songs))
    assert not missing and plan.wishes == w.plan.wishes and plan.told == w.plan.told and plan.told
    assert [p.turn for p in plan.pieces] == [p.turn for p in w.plan.pieces] and any(p.turn for p in plan.pieces)
    assert copied(plan).wishes == plan.wishes and copied(plan).told == plan.told
    assert Recorded(plan, w.options).plan.wishes


def test_a_recipe_without_marks(songs):
    w = wished(songs, seconds=30)
    data = to_recipe(w.plan, w.options, space_of(songs)[1])
    assert "wishes" not in data and "told" not in data and not any("turn" in piece for piece in data["pieces"])
    plan = from_recipe(data, *space_of(songs))[0]
    assert not plan.wishes and plan.told == () and not PartsPlan({}).wishes and plan.track_id == 100
    del data["start"]                                           # (as they were saved before there were marks)
    assert from_recipe(data, *space_of(songs))[0].track_id == 100


def test_a_recipe_without_its_starting_song():
    """It is not in the collection any more: the walk goes by the first song that carries the harmony."""
    m = with_instruments()
    w = wished(m, Row("who", (Mark(0, ""), Mark(20, "rest")), "rest"), seconds=40)
    data = to_recipe(w.plan, w.options, space_of(m)[1])
    space, tracks, parts = space_of(m)
    del tracks[100]
    assert from_recipe(data, space, tracks, parts)[0].track_id == w.plan.lanes["rest"].pieces[0].track_id != 100


def test_a_recipe_knows_the_starting_song():
    """Also if nobody played its harmony."""
    m = with_instruments()
    w = wished(m, Row("who", (Mark(0, ""), Mark(20, "rest")), "rest"), seconds=40)
    data = to_recipe(w.plan, w.options, space_of(m)[1])
    assert w.plan.lanes["rest"].pieces[0].track_id != 100 and from_recipe(data, *space_of(m))[0].track_id == 100

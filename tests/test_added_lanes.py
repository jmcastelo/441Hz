"""The lanes of a patchwork beside its first four (`hz441.parts_added`, M58): when each of them plays, whom it listens to, and that it changes nothing of
those above it. First its rules alone, on a walk of a few pieces put down by hand; then walks over made-up songs."""

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from hz441 import parts_added, parts_draft, parts_walk
from hz441.analysis.in_time import in_time
from hz441.analysis.mixed_walk import lane_labels, mixed_label
from hz441.analysis.note_fit import fits, moved
from hz441.analysis.parts import FLOOR, PLAYS
from hz441.lanes import ADDED, FOUR, ROLES, Added, heard_by, lane_names, lanes_of, others_may
from hz441.parts import PARTS
from hz441.parts.voices import BACKING, LEAD_VOICE
from hz441.parts_added import PAUSE, hears, keeps_time, lately, opens, waits_for
from hz441.parts_draft import RHYTHM, ahead_of, best_of, places
from hz441.parts_walk import BAR, PartsWalk, describe, from_recipe, to_recipe
from hz441.parts_wishes import older
from hz441.walk import WalkOptions, recipe_options
from hz441.wishes import Mark, Row, Wishes

from rules import tried
from test_bands import pieces, twice, walk, with_instruments
from test_list_of_lanes import Space
from test_parts_walk import BEATS, HAND, PATCH, SONGS

SAX, TRUMPET = Added("fifth", ("saxophone",)), Added("fifth", ("trumpet",))
WITH = Added("sixth", ("saxophone",), "with", "fifth")
ANSWER = Added("fifth", ("saxophone", "trumpet"), "answer")
CHOIR = Added("fifth", (BACKING,), "with", "voice")
FOUR_MORE = (TRUMPET, WITH, Added("seventh", ("piano",)), Added("eighth", ("percussion",)))
RHYTHMS = np.array([0b000001000001, 0b000100010001, 0b000000000001, 0b001000001000], np.uint16)      # eighths, triplets, beats, syncopes


@pytest.fixture(scope="module")
def songs():
    """The voice rests for the last five beats of every sixteen. A trumpet or a saxophone plays in half of the songs, a few voices have a choir. Each keeps
    one of four rhythms all the time; half of the trumpets are a semitone above the chord, the others on it."""
    m = with_instruments()
    n, song, rng = np.arange(len(m.times)), m.song, np.random.default_rng(3)
    level, edge, notes, leads = dict(m.level), dict(m.edge), dict(m.notes), dict(m.leads)
    level["voice"] = np.where(n % 16 >= 11, FLOOR, level["voice"]).astype(np.float32)
    level["trumpet"] = np.where(song % 4 == 1, -6.0, FLOOR).astype(np.float32)
    level["saxophone"] = np.where(song % 4 == 3, -5.0, FLOOR).astype(np.float32)
    level[LEAD_VOICE], level[BACKING] = level["voice"], np.where(song % 3 == 0, level["voice"] - 6, FLOOR).astype(np.float32)
    root = m.chord % 12
    for name, step in (("voice", 7), ("saxophone", 0), ("trumpet", np.where(song % 8 == 1, 1, 7)), (BACKING, 0), (LEAD_VOICE, 7)):
        notes[name] = np.zeros((len(n), 12), np.uint8)
        notes[name][n, (root + step) % 12] = np.where(level[name] > PLAYS, 100, 0)
        edge[name] = np.where(n % 16 == 0, FLOOR, level[name]).astype(np.float32)
        leads[name] = level[name] > PLAYS
    strikes = {name: np.where(level[name] > PLAYS, RHYTHMS[rng.integers(0, 4, SONGS)][song], 0).astype(np.uint16)
               for name in ("voice", "saxophone", "trumpet", "piano", BACKING, LEAD_VOICE)}
    return dataclasses.replace(m, level=level, edge=edge, notes=notes, leads=leads, strikes=strikes)


def sound(w, lane, what="level"):
    """(beats,) whether a lane is heard, in each beat that is planned; or which piece of it is there, −1: none."""
    out = np.zeros(max(w.ends.values()), bool) if what == "level" else np.full(max(w.ends.values()), -1)
    for k, p in enumerate(w.plan.lanes[lane].pieces):
        out[p.on:p.on + p.beats] = w.material.level[p.source][p.row:p.row + p.beats] > PLAYS if what == "level" else k
    return out


def at_once(w, lane):
    """Whether a song plays in an added lane and, meanwhile, in one above it."""
    above = list(w.lanes)[:list(w.lanes).index(lane)]
    others = [p for p in w.plan.pieces if p.lane in above]
    return any(p.track_id == q.track_id and p.on < q.on + q.beats and q.on < p.on + p.beats for p in w.plan.lanes[lane].pieces for q in others)


def whole(m, w):
    """What holds in every lane, added or not: no overlaps, its pieces on the walk's beats and on the same one of a bar in their song, and stretched
    within the limits."""
    for key, lane in w.plan.lanes.items():
        k = 0
        for p in lane.pieces:
            assert p.lane == key and p.on >= k and p.beats > 0 and p.source in w.lanes[key].sources
            assert (p.at, p.at + p.length) == pytest.approx((w.plan.when(p.on), w.plan.when(p.on + p.beats)))
            assert m.place[p.row] == p.on % BAR and m.song[p.row] == m.song[p.row + p.beats - 1] and abs(p.up) <= w.options.mix_keys
            assert p.track_id == w.plan.track_id or abs(np.log2(p.source_length / p.length)) <= np.log2(1 + w.options.mix_stretch) + 0.02
            k = p.on + p.beats
        assert k <= w.ends[key]
    return w


# --- what is known of a song's voices ----------------------------------------------------------------


def test_the_two_voices_of_a_song(project, tmp_path, monkeypatch):
    """Their levels, notes and starts are read as those of an instrument; who sings alone is the lead, and has no choir."""
    from test_parts import made_up_notes

    monkeypatch.setattr(project, "parts", type(project.parts)(tmp_path))
    emb = project.load_embedding("all")
    choir, alone = (int(t) for t in emb.track_ids[1:3])
    for tid in (choir, alone):
        rows = emb.rows(tid)
        n, times, folder = rows.stop - rows.start, emb.times[rows], project.parts.path(tid)
        folder.mkdir(parents=True)
        (folder / "info.json").write_text("{}")
        steps = int(np.ceil(10 * (times[-1] + 1)))
        np.save(folder / "levels.npy", np.full((5, steps), 0.01, np.float32))
        notes = made_up_notes(n)[1]
        played = {name: np.array([(times[k] + 0.001, times[min(k + every, n) - 1] + 0.3, pitch, 0.9) for k in range(0, n, every) for pitch in pitches])
                  for name, every, pitches in (("voice", 1, [60]), (LEAD_VOICE, 2, [60, 67]), (BACKING, 4, [60, 64, 67]))}
        if tid == choir:
            np.save(folder / "voices.npy", np.repeat(np.array([[0.008], [0.001]], np.float32), steps, 1))
            (folder / f"{BACKING}.ogg").write_bytes(b"")
            for name in (LEAD_VOICE, BACKING):
                notes |= {f"{name}_{kind}": notes[f"rest_{kind}"] for kind in ("notes", "pitch")}
        project.parts.save_notes(tid, project.cfg.key, notes)
        project.parts.save_played(tid, played if tid == choir else {"voice": played["voice"]})
    assert project.parts.voices(choir) and not project.parts.voices(alone)
    m = project.parts_material(emb, project.tracks())
    a, b = emb.rows(choir), emb.rows(alone)
    assert m.level[LEAD_VOICE][a] == pytest.approx(10 * np.log10(0.8), abs=0.01) and m.level[BACKING][a] == pytest.approx(-10, abs=0.01)
    assert (m.level[BACKING][b] == FLOOR).all() and (m.edge[BACKING][b] == FLOOR).all() and not m.notes[BACKING][b].any()
    assert np.array_equal(m.notes[LEAD_VOICE][a], m.notes["rest"][a]) and np.array_equal(m.notes[BACKING][a], m.notes["rest"][a])
    for what in (m.level, m.edge, m.notes, m.begins, m.held, m.rolls, m.strikes):
        assert np.array_equal(what[LEAD_VOICE][b], what["voice"][b], equal_nan=True) and not np.array_equal(what[LEAD_VOICE][a], what["voice"][a])
    first = lambda every: [int(k % every == 0) for k in range(8)]  # noqa: E731
    assert [m.strikes[name][a][:8].tolist() for name in ("voice", LEAD_VOICE, BACKING)] == [first(1), first(2), first(4)]
    assert [m.begins[name][a][:8].tolist() for name in ("voice", LEAD_VOICE, BACKING)] == [first(1), first(2), [3 * x for x in first(4)]]     # (one at a time)
    assert not m.strikes["voice"][:a.start].any() and set(m.usual_db) == set(m.level) and m.usual_db[BACKING] == pytest.approx(-10, abs=0.01)


# --- the list ---------------------------------------------------------------------------------------


def lanes(*more, **options):
    return lanes_of(WalkOptions(mix="patchwork", mix_more=more, **options))


def test_they_stand_below_the_first_four():
    found = lanes(*FOUR_MORE)
    assert tuple(found) == (*PARTS, *ADDED) and lanes() == FOUR == {key: found[key] for key in PARTS}
    assert [(lane.role, lane.players, lane.partner) for lane in list(found.values())[4:]] == [
        ("company", ("trumpet",), ""), ("with", ("saxophone",), "fifth"), ("company", ("piano",), ""), ("company", ("percussion",), "")]
    assert all(lane.beside and not lane.first and not lane.tune and lane.least == 0.5 for lane in list(found.values())[4:7])
    assert not found["eighth"].notes and not found["eighth"].beside and all(lane.least == -math.inf and not lane.role for lane in FOUR.values())


def test_a_handover_has_none():
    """There whole songs pass over to each other."""
    assert tuple(lanes_of(WalkOptions(mix="handover", mix_more=FOUR_MORE))) == PARTS and tuple(lanes_of(WalkOptions(mix_more=FOUR_MORE))) == PARTS


@pytest.mark.parametrize("more, names", [
    ((SAX, Added("sixth", ("piano", "organ"))), ["Saxophone", "Company"]), ((TRUMPET, WITH), ["Trumpet", "Saxophone"]),
    ((Added("fifth", ("voice", LEAD_VOICE), "second"), Added("sixth", (BACKING,), "with", "fifth")), ["Second tune", "Backing voices"]),
    ((SAX,), ["Saxophone"]), ((ANSWER,), ["Answers"]), ((SAX, WITH), ["Saxophone", "Saxophone 2"]),
    ((Added("fifth", ("voice",), "second"), Added("sixth", ("voice",), "second")), ["Voice 2", "Voice 3"]),
    ((Added("fifth", ("piano", "organ")), Added("sixth", ("piano", "organ"))), ["Company", "Company 2"])])
def test_their_names(more, names):
    """After who plays there, if only one may: then there is no need to say who does; else after their role. No two are called the same."""
    found = lane_names(options := WalkOptions(mix="patchwork", mix_more=more))
    assert [found[key] for key in ADDED if key in found] == names and len({*found.values()}) == len(found)
    assert [others_may(key, found) for key in ADDED if key in found] == [len(one.players) > 1 for one in more]
    asked = lane_names(options, Wishes().put(Row("who", (Mark(9, "organ"),), "fifth")))
    assert asked["fifth"] == ROLES[more[0].role] and others_may("fifth", asked)     # (one may ask for others than the options say)


def test_who_plays_is_said_where_several_may(songs):
    w = walk(songs, 30, mix_more=(SAX, Added("sixth", ("piano", "trumpet"))))
    first = {lane: w.plan.lanes[lane].pieces[0] for lane in w.lanes}
    said = {lane: parts_walk.player(p, w.plan.names) for lane, p in first.items()}
    assert said == dict(drums="", bass="", rest="", voice="", fifth="", sixth=first["sixth"].source.capitalize())
    assert lane_labels(w.plan) == dict(drums="Drums", bass="Bass", rest="The rest", voice="Voice", fifth="Saxophone", sixth="Company")
    assert mixed_label("part:fifth", w.plan) == "Saxophone level"


@pytest.mark.parametrize("more, why", [
    ((Added("second", ("piano",)),), "no lane 'second'"), ((SAX, TRUMPET), "no lane 'fifth'"), ((Added("bass", ("piano",)),), "no lane 'bass'"),
    ((Added("fifth", ("piano",), "chorus"),), "'chorus' is no role"), ((Added("fifth", ()),), "somebody has to play"),
    ((Added("fifth", ("drums",)),), "cannot play 'drums'"), ((Added("fifth", ("percussion",), "answer"),), "cannot play 'percussion'"),
    ((Added("fifth", ("piano",), "with"),), "cannot play with 'nobody'"), ((Added("fifth", ("piano",), "with", "fifth"),), "with 'fifth'"),
    ((Added("fifth", ("piano",), "with", "drums"),), "with 'drums'"), ((WITH, SAX), "with 'fifth'"),
    ((Added("fifth", ("piano",), "company", "voice"),), "with 'voice'")])
def test_what_cannot_be(more, why):
    with pytest.raises(ValueError, match=why):
        lanes(*more)


def test_whom_they_hear():
    """Beside the harmony: the tune and the added ones above, not the bass nor what has no notes. For a piece put among others also those below, and there
    the tune hears them too."""
    found = lanes(*FOUR_MORE)
    assert {key: heard_by(found, key) for key in found} == dict(
        drums=[], bass=[], rest=[], voice=[], fifth=["voice"], sixth=["voice", "fifth"], seventh=["voice", "fifth", "sixth"], eighth=[])
    assert {key: heard_by(found, key, everybody=True) for key in found} == dict(
        drums=[], bass=[], rest=[], voice=["fifth", "sixth", "seventh"], fifth=["voice", "sixth", "seventh"], sixth=["voice", "fifth", "seventh"],
        seventh=["voice", "fifth", "sixth"], eighth=[])


# --- when, on pieces put down by hand ------------------------------------------------------------------


def by_hand(one, above=(), there=(), at=0, solos=(), ends=None, limit=None, closing=False, upto=1000):
    """A walk whose material is one source for each lane, and its `pieces` [(lane, on, beats)], each from the row that is its beat in the walk. `there`:
    {lane: (beats,) whether it is heard}."""
    found = lanes(*above, one)
    beats = np.arange(upto)
    level = {lane: np.where(np.isin(beats, there[lane]) if lane in there else True, 0.0, FLOOR) for lane in found}
    laid = [SimpleNamespace(lane=lane, source=lane, on=on, beats=n, row=on, up=0) for lane, on, n in above_pieces(there)]
    walk = SimpleNamespace(lanes=found, ends=dict.fromkeys(found, upto) | {one.key: at} | (ends or {}), _late=laid, limit=limit, _closing=closing,
                           material=SimpleNamespace(level=level), guide=SimpleNamespace(solo=lambda beat: beat in solos), _mean=lambda lane, t: 8.0)
    walk.least_far = lambda keys: PartsWalk.least_far(walk, keys)
    return walk


def above_pieces(there):
    """One piece over all that a lane is heard in; or those that are given as `cuts`."""
    cuts = there.get("cuts", {}) if isinstance(there, dict) else {}
    return [(lane, a, b - a) for lane, at in cuts.items() for a, b in zip(at, at[1:])]


def test_company_may_play_all_the_time():
    assert opens(by_hand(SAX, at=12), "fifth", 40) == (0, 28) and opens(by_hand(Added("fifth", ("voice",), "second"), at=3), "fifth", 9) == (0, 6)


@pytest.mark.parametrize("sung, at, until, want", [
    (range(0, 11), 0, 32, (11, 21)),                            # from where the tune stops, on whichever beat of a bar, to as far as is known
    ([*range(0, 11), *range(14, 99)], 0, 32, (11, 3)),          # a rest of three beats is one
    ([*range(0, 11), *range(13, 99)], 0, 32, (32, 0)),          # of two it is a breath
    ([*range(0, 11), *range(13, 20)], 0, 32, (20, 12)),
    ([*range(0, 30)], 0, 32, (30, 2)),                          # it begins just before what is known: to be looked at again from there
    ([*range(0, 11), *range(13, 99)], 11, 32, (21, 0)),         # … which must not go on for ever: a breath from here on is none
    ([*range(0, 30)], 30, 32, (2, 0)),
    (range(0, 99), 0, 32, (32, 0))])
def test_an_answer_comes_where_the_tune_rests(sung, at, until, want):
    assert opens(by_hand(ANSWER, there=dict(voice=list(sung), cuts=dict(voice=(0, 99))), at=at), "fifth", until) == want


def test_a_solo_is_a_tune_too():
    w = by_hand(ANSWER, there=dict(voice=[*range(0, 8), *range(20, 99)], cuts=dict(voice=(0, 99))), solos=range(8, 14))
    assert opens(w, "fifth", 32) == (14, 6)


@pytest.mark.parametrize("plays, cuts, at, want", [
    (range(0, 99), (0, 12, 32), 0, (0, 12)),                    # it ends with the piece of the other,
    (range(0, 99), (0, 12, 32), 12, (0, 20)),                   # and begins with the next
    (range(0, 99), (0, 12, 32), 4, (0, 8)),
    ([*range(5, 12)], (0, 12), 0, (5, 7)),                      # it rests where the other does,
    ([*range(0, 5), *range(7, 12)], (0, 12), 0, (0, 12)),       # but not for a breath
    ([*range(0, 5), *range(8, 12)], (0, 12), 0, (0, 5)),
    ([*range(0, 5), *range(8, 12)], (0, 12), 5, (3, 4)),
    (range(0, 99), (0, 2, 12), 0, (2, 10)),                     # not for two beats alone
    (range(0, 99), (40, 60), 0, (32, 0)),                       # where the other has no piece there is nothing to play with
])
def test_a_partner_plays_when_the_other_does(plays, cuts, at, want):
    w = by_hand(WITH, (SAX,), dict(fifth=list(plays), cuts=dict(fifth=cuts)), at=at)
    assert opens(w, "sixth", 32) == want


def test_each_waits_for_those_above():
    """The first four come as they do without it; of the added ones the highest. Nobody waits for what is known as far as the walk goes."""
    far = ahead_of(8.0)
    for ends, want in (({}, None), (dict(rest=far, voice=far + 4, bass=far, drums=far), None), (dict(rest=far - 4), "rest"),
                       (dict(rest=far - 4, bass=far - 4, drums=far), "rest"), (dict(rest=far - 4, bass=far - 8), "bass"),
                       (dict(fifth=8, voice=far - 4), "voice"), (dict(fifth=8), "fifth"), (dict(fifth=8, rest=8 + far - 4), "rest")):
        assert waits_for(by_hand(WITH, (SAX,), ends=ends), "sixth") == want, ends
    assert waits_for(by_hand(SAX, ends=dict(rest=10), limit=10), "fifth") is None and waits_for(by_hand(SAX, ends=dict(rest=10), limit=11), "fifth") == "rest"
    assert waits_for(by_hand(SAX, ends=dict(rest=10, voice=10, bass=10, drums=10), closing=True), "fifth") is None
    assert waits_for(by_hand(SAX, ends=dict(rest=10, voice=8, bass=10, drums=10), closing=True), "fifth") == "voice"


def test_a_partner_changes_twice_as_often():
    w = by_hand(WITH, (SAX,))
    assert [parts_added.mean_of(w, key) for key in ("fifth", "sixth")] == [8, BAR]
    w._mean = lambda lane, t: 6.0
    assert parts_added.mean_of(w, "sixth") == BAR


@given(st.integers(1, 200), st.integers(0, 3))
@tried(60)
def test_where_a_draft_inside_a_bar_is_cut(room, late):
    """At the first beats of bars, its start and its end."""
    at = places(room, late)
    assert at[0] == 0 and at[-1] == room and at == sorted(set(at)) and all((late + k) % BAR == 0 for k in at[1:-1])


# --- the walks --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("more", [(SAX,), (ANSWER,), (CHOIR,), (TRUMPET, WITH), FOUR_MORE], ids=["company", "answer", "with the tune", "two winds", "four"])
@pytest.mark.parametrize("options", [{}, dict(mix_steady=True, mix_tune="voice,saxophone", mix_few=0.7), dict(mix_fit=False, piece=6.0)], ids=["", "steady", "all alike"])
def test_nobody_above_minds(songs, more, options):
    """The first four are the same as without them, and the added ones the same as without those below; also grown in steps."""
    w = whole(songs, walk(songs, 60, **options, mix_more=more))
    assert tuple(w.plan.lanes) == (*PARTS, *(one.key for one in more)) and w.time >= 60
    for k in range(len(more)):
        fewer = walk(songs, 60, **options, mix_more=more[:k])
        for lane in fewer.lanes:
            n = min(len(x.plan.lanes[lane].pieces) for x in (w, fewer)) - 1         # (the last may go further)
            assert n > 2 or lane in ADDED
            assert repr(w.plan.lanes[lane].pieces[:n]) == repr(fewer.plan.lanes[lane].pieces[:n])
    steps = walk(songs, 1, **options, mix_more=more)
    for _ in range(12):
        steps.more(5)
    for lane in w.lanes:
        a, b = (x.plan.lanes[lane].pieces for x in (w, steps))
        assert repr(a[:min(len(a), len(b)) - 1]) == repr(b[:min(len(a), len(b)) - 1]), lane


def test_company(songs):
    """It plays nearly all the time from the first beat on, never what sounds already, and only what agrees with the harmony."""
    w = whole(songs, walk(songs, 90, mix_more=(SAX,)))
    mine = w.plan.lanes["fifth"].pieces
    assert sound(w, "fifth")[:w.ends["rest"] - 8].mean() > 0.8 and mine[0].on < 2 * BAR and {p.source for p in mine} == {"saxophone"} and not twice(w)
    assert min(1 - p.distance for p in mine) >= 0.5 and len({p.track_id for p in mine}) > 3
    assert "fifth (saxophone): " in describe(w.plan, str) and w.plan.names["fifth"] == "Saxophone"


@pytest.mark.parametrize("fit", [True, False])
def test_where_nothing_fits_nobody_plays(songs, fit):
    """What agrees too little is left out, and what follows begins with a bar; pieces that are all alike in length as well."""
    m = dataclasses.replace(songs, chances=songs.chances.copy())
    strange = np.repeat(np.arange(SONGS) % 4 == 3, BEATS) & (np.arange(len(m.times)) % BEATS >= 8)
    m.chances[strange] = 1 / 25                                 # (the saxophones are on no chord)
    m = dataclasses.replace(m)
    w = whole(m, walk(m, 60, mix_fit=fit, mix_more=(SAX,)))
    assert sound(w, "fifth").mean() < 0.5 and all(1 - p.distance >= 0.5 for p in w.plan.lanes["fifth"].pieces)
    assert all(p.on % BAR == 0 for p in w.plan.lanes["fifth"].pieces) and w.ends["fifth"] >= 60


@pytest.mark.parametrize("seed", [0, 1])
def test_answers(songs, seed):
    """Only where the tune rests, for as long as it does; also from within a bar."""
    w = whole(songs, walk(songs, 120, seed=seed, piece=8.0, mix_fit=False, no_repeat=2, mix_more=(ANSWER,)))
    sings, mine, answers = sound(w, "voice"), w.plan.lanes["fifth"].pieces, sound(w, "fifth", "piece") >= 0
    assert len(mine) > 3 and not (sings & answers).any() and any(p.on % BAR for p in mine) and {p.source for p in mine} <= {"saxophone", "trumpet"}
    for p in mine:                                              # it comes as the tune stops, or goes on from another answer
        assert p.beats >= PAUSE or answers[p.on - 1]
        assert p.on == 0 or sings[p.on - 1] or answers[p.on - 1] or not (sings[:p.on]).any()
    upto = min(w.ends["voice"], w.ends["fifth"]) - 1
    left = [n for a, n in runs(~(sings | answers)[:upto]) if a + n < upto and not sings[a:a + n].any()]
    assert sum(left) < 0.3 * answers.sum()


def runs(there):
    edges = np.flatnonzero(np.diff(np.r_[False, there, False]))
    return [(int(a), int(b - a)) for a, b in zip(edges[::2], edges[1::2])]


@pytest.mark.parametrize("more, other", [((CHOIR,), "voice"), ((TRUMPET, WITH), "fifth")], ids=["the tune", "a trumpet"])
def test_partners(songs, more, other):
    """It plays within the pieces of the other, not where that one rests for long, and in its rhythm more often than one in four."""
    free = dict(mix_keys=6, mix_stretch=0.4, no_repeat=1, mix_more=more)
    w = whole(songs, walk(songs, 120, **free))
    key = more[-1].key
    mine, piece, theirs = w.plan.lanes[key].pieces, sound(w, other, "piece"), sound(w, other)
    assert len(mine) > 8 and all(piece[p.on] >= 0 and (piece[p.on:p.on + p.beats] == piece[p.on]).all() for p in mine)
    assert all(n < PAUSE for p in mine for _, n in runs(~theirs[p.on:p.on + p.beats]))

    def together(w):
        m, found = w.material, []
        for p in w.plan.lanes[key].pieces:
            q = next(q for q in w.plan.lanes[other].pieces if q.on <= p.on < q.on + q.beats)
            row = q.row + p.on - q.on
            found.append(in_time(m.strikes[p.source], np.array([p.row]), m.strikes[q.source][row:row + p.beats], [p.beats])[0, 0])
        return float(np.mean(np.array(found) > 0.8))
    assert together(w) > 0.6
    without = dataclasses.replace(songs, strikes={})
    deaf = walk(without, 120, **free)
    deaf.material = songs
    assert together(deaf) < 0.5


def test_it_ends_with_the_others(songs):
    w = PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_more=FOUR_MORE), seconds=40)
    w.more(60)
    assert w.ended and not w.short and len(set(w.ends.values())) == 1 and w.limit == w.ends["eighth"]
    faded = [p for lane in ADDED for p in w.plan.lanes[lane].pieces if p.on + p.beats == w.limit]
    assert faded and all(p.fade[1] == 1 for p in faded)
    own = PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_more=FOUR_MORE, mix_fade=0), seconds=40)
    own.more(60)
    assert len(set(own.ends.values())) == 1


def test_the_same_twice_and_otherwise_with_another_seed(songs):
    """Each added lane has a draw of its own: another lane below does not change it, and it is not that of the lane beside it."""
    rows = lambda **options: [(p.lane, p.row) for p in walk(songs, 60, mix_more=FOUR_MORE, **options).plan.pieces]  # noqa: E731
    assert rows(variety=5) == rows(variety=5) != rows(variety=5, seed=1)
    made = [PartsWalk(songs, 0, dataclasses.replace(PATCH, seed=seed, mix_more=FOUR_MORE)) for seed in (0, 1)]
    for w in made:
        w.more(20)
    made += [made[0].again(Wishes((Row("loudness", (Mark(at, -6.0),)),))) for at in (5, 12)]       # (planned again from there on, it draws anew)
    assert len({w.apart[lane].random() for w in made for lane in ADDED}) == 16


# --- what they listen to -------------------------------------------------------------------------------------


def test_the_worth_of_notes_beside_the_others(songs):
    """The mean of how well they fit each lane that is heard, by how many beats of it play; not those below, unless a piece is put among them."""
    w = walk(songs, 60, mix_more=(TRUMPET, WITH, Added("seventh", ("piano",))))
    t, n, laid, rows = 24, 8, w.plan.pieces, np.array([0, 40, 3 * BEATS])

    def alone(lane):
        notes = np.zeros(n, int)
        for k in range(n):
            if p := next((p for p in w.plan.lanes[lane].pieces if p.on <= t + k < p.on + p.beats), None):
                notes[k] = moved(songs.sounding_notes(p.source)[[p.row + t + k - p.on]], p.up)[0]
        return np.count_nonzero(notes), fits(songs.notes["piano"], rows, notes, np.zeros(1, int), n, 2)
    for lane, everybody, others in (("seventh", False, ("voice", "fifth", "sixth")), ("fifth", False, ("voice",)), ("fifth", True, ("voice", "sixth", "seventh"))):
        known = [alone(other) for other in others]
        want = sum(count * fit for count, fit in known) / sum(count for count, _ in known)
        assert sum(count > 0 for count, _ in known) == len(others)
        assert hears(w, lane, t, n, laid, everybody)("piano", rows, 2) == pytest.approx(want, abs=1e-6)
    assert hears(w, "voice", t, n, laid) is None and hears(w, "fifth", t, n, [p for p in laid if p.lane != "voice"]) is None
    assert hears(w, "fifth", t, n, laid)("organ", rows, 0).tolist() == [0, 0, 0]


def clashes(w, lane="fifth"):
    """The share of its pieces whose notes lie beside those of the tune."""
    m, found = w.material, []
    tune = np.zeros(max(w.ends.values()), int)
    for p in w.plan.lanes["voice"].pieces:
        tune[p.on:p.on + p.beats] = moved(m.sounding_notes(p.source)[p.row:p.row + p.beats], p.up)
    for p in w.plan.lanes[lane].pieces:
        found.append(fits(m.notes[p.source], np.array([p.row]), tune[p.on:p.on + p.beats], np.zeros(1, int), p.beats, p.up)[0] < 0)
    return np.mean(found)


def test_it_hears_the_tune(songs, monkeypatch):
    """The voice sings the fifth here, and half of the trumpets a semitone above it, which is no note of the harmony either way."""
    fifth = np.zeros((len(songs.times), 12), np.uint8)
    fifth[np.arange(len(fifth)), (songs.chord + np.where(songs.song % 8 == 1, 8, 7)) % 12] = 100
    m = dataclasses.replace(songs, notes={name: notes for name, notes in songs.notes.items() if name in ("voice",)} | {"trumpet": fifth})
    hearing = [clashes(walk(m, 90, seed=seed, no_repeat=1, mix_more=(TRUMPET,))) for seed in range(3)]
    monkeypatch.setattr(parts_walk, "hears", lambda *a, **k: None)
    deaf = [clashes(walk(m, 90, seed=seed, no_repeat=1, mix_more=(TRUMPET,))) for seed in range(3)]
    assert np.mean(hearing) < 0.3 and np.mean(deaf) > 0.5


def test_the_worth_of_rhythm(songs):
    w = walk(songs, 40, mix_more=(TRUMPET, WITH))
    p = w.plan.lanes["fifth"].pieces[1]
    cost, rows = keeps_time(w, "sixth", p.on, p.beats, w.plan.pieces), np.arange(0, SONGS * BEATS, BEATS)
    want = RHYTHM * in_time(songs.strikes["saxophone"], rows, songs.strikes["trumpet"][p.row:p.row + p.beats], [p.beats])[:, 0]
    assert cost("saxophone", rows) == pytest.approx(want) and want.max() == pytest.approx(1) and not cost("organ", rows).any()
    assert keeps_time(w, "fifth", p.on, p.beats, w.plan.pieces) is None and keeps_time(w, "sixth", p.on, p.beats, []) is None


def test_the_draft_goes_by_the_rhythm_too(songs, monkeypatch):
    """The places that are judged in full are the best by their chords and, for who plays with another, by their rhythm from there on."""
    w, seen = walk(songs, 60, mix_more=(TRUMPET, WITH)), []
    monkeypatch.setattr(parts_draft, "best_of", lambda offers, value, count: seen.append((offers, value)) or best_of(offers, value, count))
    p = max(w.plan.lanes["fifth"].pieces, key=lambda p: p.beats)
    w.ends["sixth"], at, other = p.on, places(p.beats), songs.strikes["trumpet"][p.row:p.row + p.beats]
    parts_added._how_long(w, "sixth", p.beats)
    with_it, without = list(seen), (seen.clear(), parts_draft.worths(w, "sixth", at, None), list(seen))[2]
    spans = [(a, b - a) for i, a in enumerate(at) for b in at[i + 1:]]
    assert len(with_it) == len(without) == len(spans) > 3
    for (k, n), (offers, value), (_, chords) in zip(spans, with_it, without):
        for offer, x, y in zip(offers, value, chords):
            assert x - y == pytest.approx(RHYTHM * in_time(songs.strikes[offer.source], offer.rows, other[k:], [n])[:, 0], abs=1e-5)


@pytest.mark.parametrize("late", [0, 1, 3])
@pytest.mark.parametrize("n", [3, 8])
def test_where_a_piece_may_start(songs, late, n):
    """So many beats after the first of a bar, in one song, and heard from end to end."""
    m = dataclasses.replace(songs, audible=np.arange(len(songs.times)) % 50 != 49)
    rows, beat = m.windows(n, late)
    want = [s for s in range(late, len(m.times) - n + 1) if m.first[s - late] and m.song[s - late] == m.song[s + n - 1] and m.audible[s:s + n].all()]
    assert rows.tolist() == want and beat == pytest.approx((m.ends[rows + n - 1] - m.times[rows]) / n)


def test_how_loud(songs):
    """As loud beside the starting song as its instrument usually is beside its own, wherever that one is softer or louder."""
    m = dataclasses.replace(songs, level=songs.level | {"saxophone": songs.level["saxophone"] + np.where(songs.song % 8 == 7, 4, 0).astype(np.float32)})
    w = walk(m, 90, row=2 * BEATS, mix_more=(Added("fifth", ("saxophone", "trumpet")),))
    usual = {name: float(np.median(m.level[name][m.level[name] > PLAYS])) for name in ("saxophone", "trumpet")}
    assert len({round(p.gain_db, 3) for p in w.plan.lanes["fifth"].pieces}) > 2 and {p.source for p in w.plan.lanes["fifth"].pieces} == set(usual)
    assert usual["trumpet"] < usual["saxophone"]
    for p in w.plan.lanes["fifth"].pieces:
        song = m.song[p.row]
        assert p.gain_db + m.loud[song] + m.level[p.source][p.row] == pytest.approx(m.loud[2] + usual[p.source], abs=0.01)
    assert set(w.reference) == set(PARTS)


# --- wishes, sections, another piece ----------------------------------------------------------------------------


def test_wishes_for_it(songs):
    """Who plays, and nobody; the walk is planned again from there in that lane and in those that hear it, and nowhere else."""
    w = walk(songs, 80, mix_more=FOUR_MORE)
    wishes = Wishes(length=80).put(Row("who", (Mark(20, ""), Mark(40)), "fifth"))
    a = w.again(wishes)
    a.more(80)
    for lane in (*PARTS, "eighth"):
        n = min(len(x.plan.lanes[lane].pieces) for x in (w, a)) - 4
        assert all(p is q for p, q in zip(w.plan.lanes[lane].pieces[:n], a.plan.lanes[lane].pieces[:n])), lane
    start, end = (a.plan.bar_at(t) for t in (20, 40))
    there = [sound(a, lane, "piece")[start:end] for lane in ("fifth", "sixth", "seventh")]
    assert (there[0] < 0).all() and (there[1] < 0).all() and (there[2] >= 0).any()      # (who plays with it rests as well)
    assert (sound(a, "fifth", "piece")[end:end + 32] >= 0).any() and not a.plan.told[0].why


def test_what_is_wished_of_the_others_is_heard(songs):
    """A change in the tune is one for all who hear it, from the same beat on; one in an added lane for nobody above."""
    w = walk(songs, 80, mix_more=FOUR_MORE)
    asked = lambda lane: older(w.plan, Wishes().put(Row("busy", (Mark(30, 1.0),), lane)), w.ends)  # noqa: E731
    at = w.plan.bar_at(30)
    assert {lane: set(asked(lane)) for lane in w.lanes} == dict(
        drums={"drums"}, bass={"bass"}, rest=set(w.lanes), voice={"voice", "fifth", "sixth", "seventh"}, fifth={"fifth", "sixth", "seventh"},
        sixth={"sixth", "seventh"}, seventh={"seventh"}, eighth={"eighth"})
    assert all(beat == at for lane in w.lanes for beat in asked(lane).values())


def test_a_wish_for_two_lanes(songs):
    """What changes first counts; and who plays with a lane that it does not hear goes by that one too."""
    w = walk(songs, 80, mix_more=(SAX, Added("sixth", ("trumpet",), "with", "bass")))
    at = {t: w.plan.bar_at(t) for t in (10, 30, 50)}
    for own, want in ((50, 30), (10, 10)):
        wishes = Wishes().put(Row("busy", (Mark(30, 1.0),), "voice")).put(Row("busy", (Mark(own, 1.0),), "fifth"))
        assert older(w.plan, wishes, w.ends) == dict(voice=at[30], fifth=at[want], sixth=at[want])
    assert older(w.plan, Wishes().put(Row("busy", (Mark(30, 1.0),), "bass")), w.ends) == dict(bass=at[30], sixth=at[30])


def test_a_mark_cuts_it(songs):
    """However well a piece would go on."""
    for t in (23, 31):
        w = PartsWalk(songs, 0, dataclasses.replace(PATCH, piece=8.0, mix_more=(SAX,)), wishes=Wishes((Row("loudness", (Mark(t, 3.0),), "fifth"),), 80))
        w.more(60)
        cut = w.plan.bar_at(t)
        assert not [p for p in w.plan.lanes["fifth"].pieces if p.on < cut < p.on + p.beats] and any(p.on == cut for p in w.plan.lanes["fifth"].pieces)


def test_who_is_asked_for_and_never_fits(songs):
    """There are organs, but on no chord: who may play there otherwise does so, and it is told. If nobody else may, the lane rests."""
    m = dataclasses.replace(songs, chances=songs.chances.copy())
    organs = np.repeat(np.arange(SONGS) % 4 == 2, BEATS)
    m.chances[organs] = 1 / 25
    m = dataclasses.replace(m, level=songs.level | {"organ": np.where(organs, -8.0, FLOOR).astype(np.float32)})
    for players, play in ((("saxophone",), {"saxophone"}), (("organ",), set())):
        w = PartsWalk(m, 0, dataclasses.replace(PATCH, mix_more=(Added("fifth", players),)), wishes=Wishes((Row("who", (Mark(0, "organ"),), "fifth"),), 60))
        w.more(50)
        assert {p.source for p in w.plan.lanes["fifth"].pieces} == play and w.plan.told[0].why == "Organ: none that fits here"


def test_a_second_tune_leads_its_song(songs):
    """One that only accompanies does not."""
    m = dataclasses.replace(songs, leads=songs.leads | {"saxophone": songs.leads["saxophone"] & (songs.song % 8 == 3)})
    found = {role: {int(m.song[p.row]) % 8 for p in walk(m, 90, no_repeat=2, mix_more=(Added("fifth", ("saxophone",), role),)).plan.lanes["fifth"].pieces}
             for role in ("second", "company")}
    assert found == dict(second={3}, company={3, 7})


def test_nobody_there_is_told(songs):
    w = PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_more=(Added("fifth", ("saxophone", "organ")),)),
                  wishes=Wishes(length=60).put(Row("who", (Mark(8, "organ"),), "fifth")))
    w.more(60)
    assert {p.source for p in w.plan.lanes["fifth"].pieces} == {"saxophone"} and "organ" in w.plan.told[0].why.lower()


def test_wishes_of_a_lane_that_is_not_there_are_left(songs):
    """They are kept for when it is added again."""
    wishes = Wishes(length=40).put(Row("loudness", (Mark(0, -6.0),), "fifth")).put(Row("who", (Mark(0, "piano"),), "sixth"))
    w = PartsWalk(songs, 0, PATCH, wishes=wishes)
    w.more(40)
    plain = PartsWalk(songs, 0, PATCH, wishes=Wishes(length=40))
    plain.more(40)
    assert pieces(w) == pieces(plain) and w.plan.wishes.rows == wishes.rows and w.plan.names == lane_names()


def test_it_comes_back_with_its_section(songs):
    sections = Row("section", (Mark(0, "A"), Mark(24, "B"), Mark(48, "A")))
    for back in ("same", "variation", "relative"):
        w = PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_steady=True, mix_more=(SAX, ANSWER_TOO)), seconds=72, wishes=Wishes((sections,), 72, back=back))
        w.more(80)
        whole(songs, w)
        for lane in ("fifth", "sixth"):
            mine = w.plan.lanes[lane].pieces
            came = [p for p in mine if p.of >= 0]
            first = [next(q for q in mine if q.on <= p.of < q.on + q.beats) for p in came]
            assert came or lane == "sixth"
            assert back != "same" or all((p.row, p.source) == (q.row + p.of - q.on, q.source) for p, q in zip(came, first))
            assert all(p.beats <= q.on + q.beats - p.of for p, q in zip(came, first))


ANSWER_TOO = Added("sixth", ("trumpet",), "answer")


def test_its_rests_come_back_too(songs, monkeypatch):
    """Where nothing fitted in a section, nobody plays when it comes again, even if something would fit then."""
    made = parts_added._how_long
    monkeypatch.setattr(parts_added, "_how_long", lambda w, lane, room: (8 - w.ends[lane], True) if w.ends[lane] < 8 else made(w, lane, room))
    w = PartsWalk(songs, 0, dataclasses.replace(PATCH, mix_steady=True, mix_more=(SAX,)), seconds=72,
                  wishes=Wishes((Row("section", (Mark(0, "A"), Mark(24, "B"), Mark(48, "A"))),), 72, back="same"))
    w.more(80)
    there = np.zeros(w.ends["fifth"], bool)
    for p in w.plan.lanes["fifth"].pieces:
        there[p.on:p.on + p.beats] = True
    again = next(p.on - p.of for p in w.plan.lanes["rest"].pieces if p.of >= 0)     # (from a beat of the first A to the same one of the second)
    assert not there[:8].any() and there[8:again].mean() > 0.8
    assert not there[again:again + 8].any() and there[again + 8:].mean() > 0.5


def test_another_piece(songs):
    """In an added lane it listens to those below it as well, keeps the time of its partner, and starts on the same beat of a bar. Theirs are left."""
    w = walk(songs, 90, mix_keys=3, mix_more=(TRUMPET, WITH, Added("seventh", ("saxophone", "trumpet"), "answer")))
    changed = 0
    for lane in ADDED[:3]:
        for old in list(w.plan.lanes[lane].pieces)[1:6]:
            others = [p for p in w.plan.pieces if p is not old]
            if (new := w.another(old)) is None:
                continue
            assert (new.on, new.beats, new.lane) == (old.on, old.beats, lane) and new.track_id != old.track_id and songs.place[new.row] == old.on % BAR
            assert w.exchange(old, new) and [p for p in w.plan.pieces if p is not new] == others and not twice(w)
            changed += 1
    assert changed > 6
    whole(songs, w)


def test_another_answer(songs):
    """It starts inside the bar as well."""
    w = walk(songs, 120, piece=8.0, mix_fit=False, no_repeat=2, mix_keys=6, mix_stretch=0.4, mix_more=(ANSWER,))
    late = [p for p in w.plan.lanes["fifth"].pieces if p.on % BAR]
    found = [(old, w.another(old)) for old in late]
    assert sum(new is not None for _, new in found) > 2
    assert all((songs.place[new.row], new.on, new.beats) == (old.on % BAR, old.on, old.beats) for old, new in found if new)


def test_another_piece_hears_everybody(songs, monkeypatch):
    w, asked = walk(songs, 60, mix_more=(TRUMPET, WITH)), []
    monkeypatch.setattr(parts_walk, "hears", lambda walk, lane, t, n, near, everybody=False: asked.append((lane, t, n, everybody)) and None)
    monkeypatch.setattr(parts_walk, "keeps_time", lambda walk, lane, t, n, near: asked.append((lane, "time")) and None)
    for lane in ("voice", "fifth", "sixth"):
        old = w.plan.lanes[lane].pieces[2]
        w.another(old)
        assert asked == [(lane, old.on, old.beats, True), (lane, "time")]
        asked.clear()


# --- saved, and planned on ---------------------------------------------------------------------------------------


def test_saved_and_opened(songs):
    """A recipe has the lanes among its options; the walk goes on from there, in each of them."""
    w = walk(songs, 60, mix_more=FOUR_MORE)
    tracks = {int(t): SimpleNamespace(path=f"/music/{t}.flac", label=f"song {t}") for t in songs.track_ids}
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, tracks, "all")))
    assert recipe_options(data) == w.options
    plan, missing = from_recipe(data, Space(songs), tracks, SimpleNamespace(has=lambda t, source: True))
    assert not missing and plan.names == w.plan.names and tuple(plan.lanes) == (*PARTS, *ADDED)
    assert [(p.lane, p.source, p.row, p.up) for p in plan.pieces] == [(p.lane, p.source, p.row, p.up) for p in w.plan.pieces]
    again = PartsWalk.saved(plan, songs, w.options)
    assert all(lately(again, lane, 6, w.ends[lane]) == lately(w, lane, 6, w.ends[lane]) != [] for lane in ADDED) and sorted(again.recent) == sorted(w.recent)
    assert all(again.ends[lane] == w.ends[lane] if lane in PARTS else again.ends[lane] <= w.ends[lane] for lane in w.lanes)     # (one may be resting)
    assert {p.lane for p in again.more(30)} == set(w.lanes)
    whole(songs, again)


def test_a_copy_is_its_own(songs):
    """To plan a copy on changes nothing of the walk, its draw nor the songs that were heard."""
    w = walk(songs, 30, variety=5, mix_more=(SAX,))
    a, before = w.again(w.plan.wishes), (w.apart["fifth"].bit_generator.state, pieces(w))
    a.more(60)
    assert (w.apart["fifth"].bit_generator.state, pieces(w)) == before and a.apart["fifth"].bit_generator.state != before[0]


def test_a_handover_goes_on_without_them(songs):
    found = [walk(songs, 60, base=HAND, mix_more=more) for more in ((), FOUR_MORE)]
    assert pieces(found[0]) == pieces(found[1]) and tuple(found[1].plan.lanes) == PARTS and not found[1].apart


# --- a rule -------------------------------------------------------------------------------------------------------


@st.composite
def added(draw):
    found = []
    for key in ADDED[:draw(st.integers(1, 3))]:
        role = draw(st.sampled_from(list(ROLES)))
        players = draw(st.lists(st.sampled_from(["saxophone", "trumpet", "piano", "voice", BACKING]), min_size=1, max_size=3, unique=True))
        beside = draw(st.sampled_from(["bass", "rest", "voice", *(one.key for one in found)])) if role == "with" else ""
        found.append(Added(key, tuple(players), role, beside))
    return tuple(found)


def test_the_songs_it_has_played_lately(songs):
    """In the time of so many of its pieces: after a rest one is as good as not heard, and no other lane's pieces count."""
    w = by_hand(SAX, at=40)
    w.material, w.laid = songs, [SimpleNamespace(lane=lane, row=song * BEATS, on=on, beats=n) for lane, song, on, n in (
        ("fifth", 1, 0, 8), ("voice", 2, 8, 8), ("fifth", 3, 8, 8), ("fifth", 4, 16, 4), ("bass", 5, 16, 24))]
    assert [lately(w, "fifth", recent, 20) for recent in (0, 1, 2, 9)] == [[], [4, 3], [4, 3, 1], [4, 3, 1]]
    assert [lately(w, "fifth", recent, 40) for recent in (1, 2, 3, 4)] == [[], [], [4], [4, 3]]
    w.lanes, w.ends["sixth"] = lanes(SAX, WITH), 20                                 # (a partner's are half as long)
    for p in w.laid:
        p.lane = "sixth"
    assert lately(w, "sixth", 1, 20) == lately(w, "sixth", 2, 24) == [5, 4] and lately(w, "sixth", 2, 22) == [5, 4, 3, 2]


@pytest.mark.parametrize("fit", [True, False])
def test_an_instrument_of_one_song(songs, fit):
    """It plays again after a rest, and not once in the whole walk."""
    only = dataclasses.replace(songs, level=songs.level | {"organ": np.where(songs.song == 4, -8.0, FLOOR).astype(np.float32)})
    w = walk(only, 120, mix_fit=fit, mix_keys=6, mix_stretch=0.4, mix_more=(Added("fifth", ("organ",)),))
    mine = w.plan.lanes["fifth"].pieces
    assert len(mine) > 4 and {p.track_id for p in mine} == {104} and sound(w, "fifth").mean() > 0.25


def test_a_song_comes_back_where_no_other_fits(songs):
    """Two songs have an organ that fits, and six one that never does: the two go on, however many pieces *No repeats* asks for."""
    organs, off = np.isin(songs.song, (0, 4, 8, 12, 16, 20, 24, 28)), np.isin(songs.song, (8, 12, 16, 20, 24, 28))
    chances = songs.chances.copy()
    chances[off] = 1 / 25
    m = dataclasses.replace(songs, chances=chances, level=songs.level | {"organ": np.where(organs, -8.0, FLOOR).astype(np.float32)})
    w = walk(m, 90, row=2 * BEATS, no_repeat=20, mix_keys=6, mix_stretch=0.4, mix_more=(Added("fifth", ("organ",)),))
    mine = w.plan.lanes["fifth"].pieces
    assert {p.track_id for p in mine} == {100, 104} and len(mine) > 5 and sound(w, "fifth").mean() > 0.6


@pytest.mark.parametrize("recent", [0, 1, 3])
def test_no_song_in_two_lanes_at_once(songs, recent):
    """Not even where repeats are allowed, or all pieces are alike: an added lane is not to double what sounds."""
    w = walk(songs, 90, no_repeat=recent, mix_fit=False, mix_keys=6, mix_stretch=0.4, mix_more=(SAX, Added("sixth", ("piano",))),
             pool=[100 + i for i in range(SONGS) if i % 2 == 0 or i in (3, 11, 19)])
    assert len(w.plan.lanes["fifth"].pieces) > 4 and not at_once(w, "fifth") and not at_once(w, "sixth")
    name = lambda p: int(songs.name[songs.song[p.row]])  # noqa: E731
    p = next(p for p in w.plan.lanes["rest"].pieces if name(p) != w.recent[-1])
    assert name(p) in w._lately(1, "sixth", [p]) and name(p) not in w._lately(1, "voice", [p])


@given(more=added(), row=st.integers(0, SONGS - 1), seed=st.integers(0, 3), steady=st.booleans(), fit=st.booleans(), piece=st.sampled_from([2.0, 5.0, 9.0]),
       seconds=st.sampled_from([None, 30.0, 47.0]))
@tried(12)
def test_rule_any_lanes(songs, more, row, seed, steady, fit, piece, seconds):
    """Whatever lanes are added: what holds in every lane, the first four as they were, no sound twice, and all end together."""
    options = dataclasses.replace(PATCH, seed=seed, mix_steady=steady, mix_fit=fit, piece=piece)
    w, four = (PartsWalk(songs, row * BEATS, dataclasses.replace(options, mix_more=x), seconds=seconds) for x in (more, ()))
    for x in (w, four):
        x.more(45)
    whole(songs, w)
    for lane in PARTS:
        n = min(len(x.plan.lanes[lane].pieces) for x in (w, four)) - (0 if seconds and seconds < 45 else 1)
        assert repr(w.plan.lanes[lane].pieces[:n]) == repr(four.plan.lanes[lane].pieces[:n])
    assert not any(at_once(w, lane) for lane in w.apart)
    assert all(1 - p.distance >= 0.5 - 1e-6 for key, kind in w.lanes.items() if kind.role and kind.notes for p in w.plan.lanes[key].pieces)
    if seconds == 30.0:
        assert w.ended and len(set(w.ends.values())) == 1

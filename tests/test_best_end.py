"""Where the pieces of the harmony and of the drums end, if they are as long as they fit (`parts_draft.best_end`): the choice alone, then walks over
made-up songs."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from hz441.parts import PARTS
from hz441.parts_choice import Choice, turned
from hz441.parts_draft import HOLD, INTO, NOWHERE, PHRASE, SECTION, TRUST, best_end, lengths
from hz441 import parts_walk
from hz441.lanes import FOUR
from hz441.parts_walk import BAR, HELD_COST, JOIN, PartsWalk, begins_what
from hz441.wishes import Mark, Row, Wishes

from rules import tried
from test_bands import with_instruments
from test_parts_walk import BEATS, HAND, PATCH, SONGS, STEADY, check, material

FOUND = Choice(40, 0, 1.0, 1.0, "")


# --- how long it may be ---------------------------------------------------------------------------


@given(mean=st.integers(1, 20), left=st.integers(1, 60))
@tried(100)
def test_lengths(mean, left):
    """Whole bars, from half to one and a half times as long; where something changes another piece has room, or this one ends there."""
    mean, left = mean * BAR, left * BAR
    found = lengths(mean, left)
    least = max(BAR, mean // 2 // BAR * BAR)
    assert found == [n for n in range(BAR, left + 1, BAR) if mean / 2 - BAR < n <= mean * 1.5 and n >= least and (n == left or n <= left - least)]
    assert (left in found) == (least <= left <= mean * 1.5) and (not found) == (left < least)


# --- the choice alone --------------------------------------------------------------------------------


def taken(worth, mean=32, left=200, lane="rest", turns=None, lasts=lambda n: True, before=(), beats=32):
    """How long a piece becomes if `worth` is {beats: what can best come after it}, 0.5 else. `turns`: {beats: what ends there}; `before`: the lane's pieces."""
    asked = []

    def worth_after(lane, found, ends, beats):
        asked.append((lane, found, beats))
        return np.array([worth.get(n, 0.5) for n in ends], float)
    laid = [SimpleNamespace(lane=who, on=on, beats=n) for who, on, n in before]
    turn = lambda rows: np.array([(turns or {}).get(int(row) - FOUND.row, 0) for row in rows])  # noqa: E731
    walk = SimpleNamespace(material=SimpleNamespace(turn=turn), laid=laid, worth_after=worth_after,
                           lasts=lambda lane, found, n, pace: pace == 0.6 and lasts(n))
    n = best_end(walk, lane, FOUND, beats, mean, left, 0.6)
    assert all(x == (lane, FOUND, beats) for x in asked)
    return n


def test_where_the_best_can_come():
    assert taken({44: 0.6}) == 44 and taken({20: 0.6, 44: 0.55}) == 20


def test_of_those_as_good_the_nearest_to_the_mean():
    assert taken({}) == 32 and taken({16: 0.7, 40: 0.7, 20: 0.7}) == 40 and taken({}, mean=16) == 16


def test_only_as_far_as_it_can_last():
    """And as it was chosen if it can last for none of them, or nothing may be cut."""
    assert taken({44: 0.9}, lasts=lambda n: n <= 24) == 24 and taken({}, lasts=lambda n: n == 20) == 20
    assert taken({}, lasts=lambda n: False, beats=28) == 28 and taken({12: 0.9}, left=12, beats=12) == 12
    assert taken({40: 0.9, 44: 0.8}, left=44) == 44                                     # (after 40 nothing would fit before the change)


def test_the_end_of_a_phrase_and_of_a_section():
    """A phrase counts for the harmony only; a section counts as one too, and for the drums by itself."""
    assert taken({}, turns={24: 1}) == 24 and taken({}, turns={24: 1, 44: 2}) == 44 and taken({}, turns={24: 1, 44: 2}, lane="drums") == 44
    assert taken({}, turns={24: 1}, lane="drums") == 32
    for extra, more, lane in ((PHRASE, 1, "rest"), (PHRASE + SECTION, 2, "rest"), (SECTION, 2, "drums")):
        assert taken({20: 0.5 + extra + 0.01}, turns={44: more}, lane=lane) == 20 and taken({20: 0.5 + extra - 0.01}, turns={44: more}, lane=lane) == 44


def test_the_mean_is_held():
    """After pieces that were short the next is rather long, and the other way round; only its own lane's last ones count, and not the first."""
    short, long = ([("rest", 100 + k, n) for k in range(TRUST)] for n in (16, 48))
    assert taken({}, before=short) == 48 and taken({}, before=long) == 16
    for before, other in ((short, 48), (long, 16)):                                     # half a mean off, it is worth HOLD to go as far to the other side
        assert taken({32: 0.5 + HOLD - 0.01}, before=before) == other and taken({32: 0.5 + HOLD + 0.01}, before=before) == 32
    assert taken({}, before=[*short, *long]) == 16 and taken({}, before=[("drums", 100, 16), ("rest", 0, 16)]) == 32


# --- what can come after an end -------------------------------------------------------------------


@pytest.fixture(scope="module")
def songs():
    """Each has a chord of its own choice for every bar, in phrases of eight bars and sections of sixteen; some of the notes sound across bar lines."""
    rng = np.random.default_rng(5)
    chord = np.repeat(rng.choice([0, 5, 7, 21, 14], SONGS * BEATS // BAR), BAR)
    chances = np.full((len(chord), 25), 0.2 / 24, np.float32)
    chances[np.arange(len(chord)), chord] = 0.8
    at = np.arange(SONGS * BEATS) % BEATS
    m = with_instruments()
    return dataclasses.replace(m, chances=chances, held={"rest": rng.random((len(chord), 2)) * (rng.random((len(chord), 1)) < 0.5)},
                               turns=np.where(at % 64 == 0, 2, at % 32 == 0).astype(np.int8))


def walk(m, options=PATCH, seconds=90, row=0, rows=(), length=None, **changes):
    w = PartsWalk(m, row, dataclasses.replace(options, **(dict(piece=8.0, mix_keys=2, mix_stretch=0.2) | changes)), seconds=length, wishes=Wishes(tuple(rows), length))
    w.more(seconds)
    return w


@pytest.mark.parametrize("rows", [(), (Row("key", (Mark(0, 3),)),)], ids=["", "in a key"])
@pytest.mark.parametrize("lane", ["rest", "drums"])
@pytest.mark.parametrize("options", [STEADY, PATCH], ids=["steady", "following"])
def test_what_an_end_is_worth(songs, options, lane, rows):
    """As if the piece had that length, and the next were chosen as it always is."""
    w, m = walk(songs, options, seconds=30, rows=rows, no_repeat=20), songs
    found, beats, ends = Choice(9 * BEATS + 16, int(lane == "rest"), 1.0, 1.0, lane), 32, [12, 24, 32, 48]
    got, t = w.worth_after(lane, found, ends, beats), w.ends[lane]
    shut = [*w._lately(19, lane), int(m.name[m.song[found.row]])]
    pace = w._own_pace(found.row, 12) if lane == "rest" else w._pace(t, 48)             # (the harmony's song has the walk's beat)
    offers = w._offers(lane, beats, shut, pace, (), None)
    due = []
    for n in ends:
        end = found.row + n
        if lane == "rest":
            fine = [x.within(m, JOIN, 2 * JOIN) for x in offers]
            worth = w._worth(fine, pace, turned(m.chances[end - JOIN:end + JOIN], found.up), JOIN,
                             lambda source, s: w._harmony(beats)(source, s) + w._whole_notes(beats)(source, s) + INTO * (m.turns[s] > 0),
                             w._chords_wished(t, beats))[1]
            due.append(worth.max() - HELD_COST * m.held["rest"][end - 1, 1])
        else:
            same = min(8, n)
            due.append(w._worth(offers, pace, None, 0, lambda _, s, a=end - same, same=same: w._groove_cost(a, s, same), None)[1].max())
    assert got == pytest.approx(due, abs=1e-5) and np.ptp(due) > 0.01


def test_where_nothing_has_to_come_or_nothing_can(songs):
    """At the walk's end an end is as good as can be; where its song is over nobody knows its chords."""
    w = walk(songs, STEADY, seconds=30)
    last = Choice(3 * BEATS - 32, 0, 1.0, 1.0, "rest")
    assert w.worth_after("rest", last, [16, 32], 32)[1] == NOWHERE < w.worth_after("rest", last, [16, 32], 32)[0]
    for lane in ("rest", "drums"):
        w.limit = w.ends[lane] + 32
        assert (w.worth_after(lane, last, [16, 32, 36], 32) == 1.0).tolist() == [False, True, True]
    w.pool[:] = False
    assert (w.worth_after("drums", last, [16, 20], 32) == NOWHERE).all()


def test_who_can_last(songs):
    """Within its song, near the walk's beat, what has not been played, and not beside the same sound."""
    w = walk(songs, STEADY, seconds=30, mix_stretch=0.05)
    pace, own = w.plan.beat, songs.durations.reshape(SONGS, -1).mean(1)
    near, far = int(np.abs(np.log2(own / pace)).argmin()), int(np.abs(np.log2(own / pace)).argmax())
    at = near * BEATS + BEATS - 32
    w.played["rest"][:] = False
    w._late.clear()
    assert w.lasts("rest", Choice(at, 0, 1.0, 1.0, ""), 32) and not w.lasts("rest", Choice(at, 0, 1.0, 1.0, ""), 36)
    assert not w.lasts("rest", Choice(far * BEATS, 0, 1.0, 1.0, ""), 16) and w.lasts("rest", Choice(far * BEATS, 0, 1.0, 1.0, ""), 16, own[far])
    w.played["rest"][at + 20] = True
    assert w.lasts("rest", Choice(at, 0, 1.0, 1.0, ""), 20) and not w.lasts("rest", Choice(at, 0, 1.0, 1.0, ""), 24)
    w.played["rest"][:] = False
    beside = next(p for p in w.laid if p.lane == "bass")
    for source, may in (("piano", False), ("voice", True)):     # (the piano is in the rest)
        w._late.append(dataclasses.replace(beside, lane="voice", source=source, track_id=int(songs.track_ids[near]), on=w.ends["rest"] + 16))
        assert w.lasts("rest", Choice(at, 0, 1.0, 1.0, ""), 32) == may and w.lasts("rest", Choice(at, 0, 1.0, 1.0, ""), 16)
        w._late.clear()
    level = {"rest": songs.level["rest"].copy()}
    level["rest"][at + 12:at + 32] = -100
    w.material = dataclasses.replace(songs, level={**songs.level, **level})
    assert w.lasts("rest", Choice(at, 0, 1.0, 1.0, ""), 12) and not w.lasts("rest", Choice(at, 0, 1.0, 1.0, ""), 32)


def test_what_a_lane_has_not_played(songs):
    """None of the beats of a window, whichever it has played: nothing, a beat alone, the first and the last, or several pieces."""
    w, s, rng = walk(songs, seconds=10), songs.windows(8)[0], np.random.default_rng(0)
    for runs in ([], [(0, 1)], [(len(songs.times) - 1, len(songs.times))], [(98, 100), (101, 108)], [(0, 40), (40, 64)],
                 *([(a, a + int(rng.integers(1, 60))) for a in rng.integers(0, len(songs.times) - 60, 9)] for _ in range(10))):
        heard = np.zeros(len(songs.times), bool)
        for a, b in runs:
            heard[a:b] = True
        w.played["bass"] = heard
        for n in (1, 4, 8):
            assert w._new(s, n, "bass").tolist() == [not heard[k:k + n].any() for k in s]


@pytest.mark.parametrize("stretch", [0.0, 0.12, 1.0])
def test_near_enough_to_the_beat(songs, stretch):
    """Faster or slower by as much as the walk may stretch, and no more."""
    w, most = walk(songs, seconds=10, mix_stretch=stretch), 1 + stretch
    beat = 0.5 * np.array([1, most, 1 / most, 1.01 * most, 0.99 / most])
    assert w._free(np.zeros(5, int), beat, [], 0.5).tolist() == [0, 1, 2]


def test_the_harmony_has_the_beat_of_its_song(songs):
    """Where the walk follows it, unless it is told which beat to be near to."""
    w = walk(songs, seconds=30, mix_stretch=0.05)
    own = songs.durations.reshape(SONGS, -1).mean(1)
    far = Choice(int(np.abs(np.log2(own / w._pace(w.ends["rest"] - 8, 8))).argmax()) * BEATS, 0, 1.0, 1.0, "")
    w.played["rest"][:] = False
    w._late.clear()
    assert w.lasts("rest", far, 16) and not w.lasts("rest", far, 16, w._pace(w.ends["rest"] - 8, 8))


@pytest.fixture
def asked(monkeypatch):
    """(lane, mean, left, pace) of each piece whose end is looked for."""
    found = []
    monkeypatch.setattr(parts_walk, "best_end", lambda w, lane, choice, beats, mean, left, pace=None: (
        found.append((lane, mean, left, pace, w.ends[lane], choice)), best_end(w, lane, choice, beats, mean, left, pace))[1])
    return found


def test_whose_ends_are_looked_for(songs, asked):
    """The harmony's and the drums', but where the harmony's chords are asked for: few songs have them, and its pieces are as short as it takes."""
    walk(songs)
    assert {lane for lane, *_ in asked} == {"rest", "drums"} and {mean for _, mean, *_ in asked} == {32}
    asked.clear()
    w = walk(songs, rows=[Row("chords", (Mark(20, "F G C Am"),))])
    last = max(at for lane, *_, at, _ in asked if lane == "rest")
    assert last < w.plan.beat_at(20) and max(at for lane, *_, at, _ in asked if lane == "drums") > w.plan.beat_at(40)
    asked.clear()
    walk(songs, mix_fit=False)
    assert not asked


def test_pieces_that_keep_their_length(songs, asked, monkeypatch):
    """Where a section comes back and what played there does not fit, others play, as long as it did; and a harmony that holds the tune leads for so long."""
    monkeypatch.setattr(parts_walk, "comes_back", lambda *_: None)
    w = walk(songs, rows=[Row("section", (Mark(0, "A"), Mark(20, "B"), Mark(40, "A")))], length=60.0)
    again = w.plan.beat_at(40)                                  # (or the bar before)
    assert {lane for lane, *_, at, _ in asked if at < again - BAR} == {"rest", "drums"} and not [at for *_, at, _ in asked if at >= again - BAR]
    asked.clear()
    w = walk(songs, rows=[Row("who", (Mark(0, "voice"), Mark(10, "saxophone", along=True)), "voice")])
    assert len(w.guide.solos) > 1 and not {at for lane, *_, at, _ in asked if lane == "rest"} & set(w.guide.solos)


def test_near_to_which_beat(songs, asked):
    """That of the walk, or that of a mark at which another tempo is asked for: whichever its song was chosen for. Where the walk's beat is steady it is the walk's."""
    limit = np.log2(1.06) + 2e-3
    w = walk(songs, rows=[Row("tempo", (Mark(0, 105), Mark(30, 135)))], mix_stretch=0.06)
    lead = [(pace, at, w._own_pace(found.row, 16)) for lane, _, _, pace, at, found in asked if lane == "rest"]
    assert len(lead) > 3 and all(abs(np.log2(own / pace)) < limit for pace, _, own in lead)
    paces = {at: 60 / pace for pace, at, _ in lead}
    assert any(at >= w.plan.beat_at(28) and bpm == pytest.approx(135, rel=0.08) for at, bpm in paces.items())
    asked.clear()
    walk(songs, STEADY)
    assert {pace for _, _, _, pace, *_ in asked} == {None}


def test_no_further_than_something_changes(songs, asked):
    """A wish for the lane, the walk's end, and the harmony's if nobody can go on with it; and not so far that the end would have to be known sooner."""
    w = walk(songs, STEADY, rows=[Row("busy", (Mark(40, 0.5),), "drums")], length=80.0)
    mark = w.plan.beat_at(40)
    drums = {at: left for lane, _, left, _, at, _ in asked if lane == "drums"}
    near = [(at, left) for at, left in drums.items() if 0 < mark - at <= 64]
    assert near and all(left == mark - at for at, left in near) and all(at + left <= w.limit for at, left in drums.items())
    asked.clear()
    w = walk(songs, length=90.0, seconds=200, mix_fade=4)
    assert abs(w.plan.length - 90) < 3 and w.fading == 4 * BAR
    few = PartsWalk(songs, 0, dataclasses.replace(PATCH, piece=8.0, mix_keys=2, mix_stretch=0.02), pool=songs.track_ids[:3])
    few.more(600)
    assert few.ended and few._closing and {few.plan.end(lane) for lane in PARTS} == {few.plan.length}


# --- the form of the songs ---------------------------------------------------------------------------


def test_what_begins_where():
    """Of two songs, and one without a beat: each begins with a section, as what follows the last beat of all does."""
    emb = SimpleNamespace(offsets=np.array([0, 6, 6, 10]), parts=np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0]), phrases=np.array([0, 0, 1, 2, 2, 3, 3, 3, 4, 5]))
    turns = begins_what(emb)
    assert turns.tolist() == [2, 0, 1, 2, 0, 1, 2, 0, 2, 1]
    m = dataclasses.replace(material(), turns=np.resize(turns, SONGS * BEATS))
    assert m.turn(np.array([0, 2, 4, SONGS * BEATS])).tolist() == [2, 1, 0, 2] and material().turn(np.array([0, SONGS * BEATS])).tolist() == [0, 0]
    assert begins_what(SimpleNamespace(offsets=emb.offsets, parts=None, phrases=emb.phrases)) is None
    assert begins_what(SimpleNamespace(offsets=emb.offsets, parts=emb.parts, phrases=None)) is None


def ends(walks, lane, *what):
    """Of the pieces of a lane that were free to end where they do, how many end with one of these."""
    found = [w.material.turn(np.array([p.row + p.beats]))[0] in what for w in walks for p in w.laid if p.lane == lane and p.on > 0]
    assert len(found) > 20
    return np.mean(found)


@pytest.mark.slow("a dozen walks")
def test_pieces_end_with_phrases_and_sections(songs):
    """The harmony's with phrases, more than if nobody knew them, and it begins with them; the drums' with sections, not with phrases."""
    rows = [row * BEATS for row in range(0, SONGS, 7)]
    knows, not_ = ([walk(m, row=row) for row in rows] for m in (songs, dataclasses.replace(songs, turns=None)))
    for w in not_:
        w.material = songs
    assert ends(knows, "rest", 1, 2) > 0.6 > 0.4 > ends(not_, "rest", 1, 2)
    assert ends(knows, "drums", 2) > ends(not_, "drums", 2) + 0.15 and ends(knows, "drums", 1) < 0.3
    begun = {k: np.mean([songs.turns[p.row] > 0 for w in walks for p in w.harmony[1:]]) for k, walks in (("knows", knows), ("not", not_))}
    assert begun["knows"] > begun["not"] + 0.15


@pytest.mark.parametrize("options", [dataclasses.replace(PATCH, mix_fit=False), HAND], ids=["alike", "handover"])
def test_where_phrases_do_not_matter(songs, options):
    """If all pieces are alike, or songs are handed over."""
    made = [walk(m, options) for m in (songs, dataclasses.replace(songs, turns=None))]
    assert made[0].laid and [(p.lane, p.row, p.beats) for p in made[0].laid] == [(p.lane, p.row, p.beats) for p in made[1].laid]


@pytest.mark.slow("some minutes of a dozen walks")
@pytest.mark.parametrize("options", [PATCH, STEADY], ids=["following", "steady"])
@pytest.mark.parametrize("beats", [8, 16])
def test_as_long_on_average(songs, options, beats):
    """Twice as long as the bass and the tune are to be, from half to one and a half times that, and not all alike."""
    for lane in ("rest", "drums"):
        found = [p.beats for row in range(0, SONGS, 9) for p in walk(songs, options, 120, row * BEATS, mix_beats=beats).laid if p.lane == lane and p.on > 0]
        mean = beats * FOUR[lane].long
        assert np.mean(found) == pytest.approx(mean, rel=0.12) and mean / 2 <= min(found) < max(found) <= mean * 1.5 and len(set(found)) > 3


def test_they_keep_the_limits_of_any_piece(songs):
    for options in (PATCH, STEADY):
        check(songs, walk(songs, options))


# --- the same song twice --------------------------------------------------------------------------------


def two_at_once(w):
    """Whether two lanes play the same song at once after the walk's first pieces; how often the harmony goes on with its own song."""
    first = max(p.on + p.beats for p in w.laid if p.on == 0)
    later = [p for p in w.laid if p.on >= first]
    lead = w.harmony
    return (any(p.track_id == q.track_id for p in later for q in w._meanwhile(w.laid, p.lane, p.on, p.beats)),
            sum(a.track_id == b.track_id for a, b in zip(lead, lead[1:])))


@pytest.mark.parametrize("few", [0.0, 1.0])
def test_no_song_in_two_lanes_at_once(songs, few):
    """However far ahead the harmony is known. Only its company could be of its own song: that is not counted."""
    found = [two_at_once(walk(songs, seconds=60, row=row * BEATS, mix_few=few, no_repeat=6)) for row in range(0, SONGS, 9)]
    assert found == [(False, 0)] * len(found)


def test_who_plays_meanwhile_is_left_out(songs, monkeypatch):
    """In every lane, and while it is thought over how long a piece fits; of the lane's own songs the harmony's last. Not if all pieces are alike."""
    seen, offers = [], PartsWalk._offers

    def listen(self, lane, n, shut, pace, meanwhile=(), *more, **named):
        if len(shut) > 5 and (beside := {int(self.material.name[self.material.song[p.row]]) for p in meanwhile}):
            seen.append((lane, beside <= set(shut)))
        return offers(self, lane, n, shut, pace, meanwhile, *more, **named)
    monkeypatch.setattr(PartsWalk, "_offers", listen)
    walk(songs, STEADY, no_repeat=6, mix_alike=0.0)             # (only here the drums are planned further than the harmony)
    w = walk(songs, no_repeat=6)
    assert {lane for lane, _ in seen} == set(PARTS) and all(out for _, out in seen)
    late, last = [p for p in w.laid if p.lane == "bass"][:1], int(songs.name[songs.song[w.last["rest"].row]])
    w.recent[-6:] = range(200, 206)
    assert w._lately(6, "rest", late) == [*range(200, 206), int(songs.name[songs.song[late[0].row]]), last]
    assert w._lately(6, "drums", late) == w._lately(6, "rest", late)[:-1] and w._lately(1, "rest", late) == [205]
    w.options = dataclasses.replace(w.options, mix_fit=False)
    assert w._lately(6, "rest", late) == [*range(200, 206)]


def test_songs_may_come_together_if_repeats_are_allowed(songs):
    assert any(two_at_once(walk(songs, row=row * BEATS, mix_few=1.0, no_repeat=1))[0] for row in range(0, SONGS, 9))


def test_its_own_song_is_no_company(songs):
    """A song whose chords nobody else has: what its own bass would agree with it says nothing."""
    chord = songs.chances.argmax(1)
    chances = np.full_like(songs.chances, 0.2 / 24)
    lone = np.arange(len(chord)) < BEATS
    chances[np.arange(len(chord)), np.where(lone, 18, 0)] = 0.8
    w = PartsWalk(dataclasses.replace(songs, chances=chances), 5 * BEATS, dataclasses.replace(PATCH, mix_keys=0))
    alone, usual = (w._company(Choice(row, 0, 1.0, 1.0, "rest"), 16) for row in (0, 9 * BEATS))
    assert alone < 0.1 < 0.5 < usual


def test_each_lane_plays(songs):
    w = walk(songs)
    assert all(any(p.lane == lane and p.on > 0 for p in w.laid) for lane in PARTS)

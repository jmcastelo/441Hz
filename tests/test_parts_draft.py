"""Pieces as long as they fit (`hz441.parts_draft`): the draft and its price alone, then walks over made-up songs whose chords soon part."""

import dataclasses
import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from hz441 import parts_draft, parts_walk
from hz441.parts_choice import Offer
from hz441.parts_draft import AHEAD, FALLS, LEAST_AHEAD, PLACES, Price, agreements, ahead_of, best_of, first_piece, mean_at, places, price_of
from hz441.parts_walk import BAR, PartsWalk
from hz441.walk import WalkOptions
from hz441.wishes import Mark, Row, Wishes

from rules import tried
from test_bands import with_instruments
from test_parts_walk import BEATS, SONGS, check, material

FIT = WalkOptions(mix="patchwork", piece=8.0, mix_keys=3, mix_stretch=0.4, variety=1)
ALIKE = dataclasses.replace(FIT, mix_fit=False)


# --- the price --------------------------------------------------------------------------------------


@given(mean=st.floats(1, 200), more=st.floats(1.01, 3))
@tried(30)
def test_the_price_of_a_length(mean, more):
    """The dearer a change, the longer the pieces; and what a length costs gives that length."""
    assert mean_at(price_of(mean)) == pytest.approx(mean) and price_of(mean * more) > price_of(mean)


def test_prices_measured_in_the_library():
    """New ideas §13.23."""
    assert [round(price_of(mean), 2) for mean in (8, 16, 32, 64)] == [1, 4, 5.66, 8] and price_of(FALLS - 1e-9) == pytest.approx(price_of(FALLS))


def test_the_price_learns_from_what_it_gave():
    """Pieces twice as long as the rule has them, again and again: it asks for half as long."""
    price, paid = Price(), []
    for k in range(200):
        paid.append(price.of(12.0))
        price.told(10 * k, 2 * mean_at(paid[-1]), paid[-1])
    assert paid[0] == price_of(12.0) and paid[1] < paid[0] and mean_at(paid[-1]) == pytest.approx(6, abs=0.3)
    assert price.upto(0).of(12.0) == paid[0] and price.upto(30).of(12.0) == paid[3] and len(price.had) == 200


# --- the draft --------------------------------------------------------------------------------------------


def test_how_far_ahead():
    assert [ahead_of(mean) for mean in (2, 8, 9, 15, 20.1)] == [LEAST_AHEAD, 16, 20, 32, 44] and AHEAD == 2


@given(bars=st.integers(1, 60))
@tried(30)
def test_where_a_draft_is_cut(bars):
    """At whole bars, all of them if they are few, from its start to its end."""
    at = places(bars * BAR)
    steps = np.diff(at)
    assert at[0] == 0 and at[-1] == bars * BAR and len(at) <= PLACES + 1 and not any(k % BAR for k in at)
    assert (steps[:-1] == steps[0]).all() and 0 < steps[-1] <= steps[0] and (bars > PLACES or len(at) == bars + 1)


@st.composite
def drafts(draw):
    at = np.cumsum([0, *draw(st.lists(st.integers(1, 3), min_size=1, max_size=5))]) * BAR
    worth = np.full((len(at), len(at)), -np.inf)
    for i, j in itertools.combinations(range(len(at)), 2):
        worth[i, j] = draw(st.one_of(st.floats(-1, 1.5), st.floats(-1, 1.5), st.just(-np.inf)))
    return worth, at.tolist(), draw(st.floats(0, 8))


@given(draft=drafts())
@tried(60)
def test_the_first_piece_of_the_best_draft(draft):
    """Against every way to cut the time into pieces; where no piece can start, nobody plays to the next place."""
    worth, at, price = draft
    last, best = len(at) - 1, {}

    def most(i):
        if i == last:
            return 0.0
        found = [(at[j] - at[i]) * worth[i, j] - price + most(j) for j in range(i + 1, last + 1) if np.isfinite(worth[i, j])]
        best[i] = max(found) if found else most(i + 1)
        return best[i]
    total, got = most(0), first_piece(worth, at, price)
    if not np.isfinite(worth[0]).any():
        assert got is None
    else:
        j = at.index(got)
        assert got * worth[0, j] - price + most(j) == pytest.approx(total)


def test_places_that_agree_best():
    offers = [Offer("voice", np.arange(5), np.ones(5)), Offer("piano", np.arange(5, 8), np.ones(3)), Offer("organ", np.array([9]), np.ones(1))]
    values = [np.array([0.1, 0.9, 0.3, 0.8, 0.2]), np.array([0.7, 0.0, 0.95]), np.array([0.05])]
    best = best_of(offers, values, 4)
    assert [(x.source, x.rows.tolist(), len(x.beat)) for x in best] == [("voice", [1, 3], 2), ("piano", [5, 7], 2)]
    assert best_of(offers, values, 9) is offers


# --- songs whose chords soon part --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def songs():
    """Each has a chord of its own choice for every two beats: none goes along with another for long."""
    rng = np.random.default_rng(3)
    chord = np.repeat(rng.choice([0, 5, 7, 21, 14], SONGS * BEATS // 2), 2)
    chances = np.full((len(chord), 25), 0.2 / 24, np.float32)
    chances[np.arange(len(chord)), chord] = 0.8
    return material(3, chances=chances)


def walk(m, options=FIT, seconds=120, row=0, wishes=None, **changes):
    w = PartsWalk(m, row, dataclasses.replace(options, **changes), seconds=seconds, wishes=wishes)
    w.more(seconds)
    return w


def chosen(w, *lanes):
    """The pieces of these lanes that were free to end where they do."""
    return [p for p in w.laid if p.lane in (lanes or ("bass", "voice")) and p.on > 0 and p.on + p.beats < w.limit]


def beside_its_own(w, piece):
    """Whether another lane plays the same song meanwhile."""
    return any(p.track_id == piece.track_id for p in w._meanwhile(w.laid, piece.lane, piece.on, piece.beats))


def agreement(pieces):
    return np.average([1 - p.distance for p in pieces], weights=[p.beats for p in pieces])


@pytest.mark.parametrize("keys", [0, 2])
def test_agreements_of_all_lengths_at_once(songs, keys):
    """As `_best_key` finds them one by one; none where the song is over before."""
    w, ends = PartsWalk(songs, 0, dataclasses.replace(FIT, mix_keys=keys)), [4, 8, 20]
    starts, rng = songs.windows(BAR)[0][::7], np.random.default_rng(0)
    sounding = np.repeat(rng.dirichlet(np.ones(25) * 0.05, 8), [1, 3, 1, 6, 2, 1, 5, 1], axis=0).astype(np.float32)   # (a short chord counts for less)
    left = songs.offsets[songs.song[starts] + 1] - starts
    got = agreements(songs.chances, songs.chord, starts, left, sounding, ends, keys)
    for j, n in enumerate(ends):
        fits = left >= n
        assert np.allclose(got[fits, j], w._best_key(starts[fits], sounding[:n])[0], atol=1e-5) and np.isneginf(got[~fits, j]).all()
    assert (left < 20).any()


def plain(w, lane, room, price, players):
    """What the next piece of a lane should last, each piece of its draft chosen as any piece of a walk is."""
    def worth(t, beats):
        sounding, extra, notes = w._beside_the_rest(lane, t, beats)
        pace, meanwhile = w._pace(t, beats), w._meanwhile(w._late, lane, t, beats)
        found = w._choose(lambda recent: w._offers(lane, beats, w._lately(recent, lane, meanwhile), pace, meanwhile, players), pace, sounding,
                          extra=extra, notes=notes, recents=w._recents(players))
        return found.value if found else -np.inf
    at = places(room)
    return first_piece(np.array([[worth(w.ends[lane] + a, b - a) if b > a else -np.inf for b in at] for a in at]), at, price)


@pytest.mark.slow("each piece of a walk is thought over in two ways")
@pytest.mark.parametrize("asked", [(), ("saxophone",)], ids=["whoever fits", "a saxophone"])
def test_the_quick_way_finds_what_the_plain_one_does(songs, monkeypatch, asked):
    """If all places are judged. Who is asked for comes first, and the others where they cannot play."""
    found, quick = [], parts_draft.as_it_fits

    def both(w, lane, room, mean):
        players, price = w.guide.players(lane, w.ends[lane]) or None, w.price.of(mean)
        due = [plain(w, lane, room, price, who) for who in dict.fromkeys((players, None))]      # (for those asked for, then for all)
        found.append((lane, due, quick(w, lane, room, mean)))
        return found[-1][-1]
    monkeypatch.setattr(parts_walk, "as_it_fits", both)
    monkeypatch.setattr(parts_draft, "JUDGED", 10 ** 6)
    wishes = Wishes((Row("who", (Mark(0, "saxophone"),), "voice"),), 60.0) if asked else None
    rng, n = np.random.default_rng(1), len(songs.times)
    notes = {name: np.where(rng.random((n, 12)) < 0.25, 100, 0).astype(np.uint8) for name in ("bass", "rest", "voice", "saxophone")}
    w = walk(with_instruments(chances=songs.chances, notes=notes), seconds=60, wishes=wishes, mix_tune="voice,saxophone")
    assert len(found) > 8 and all(got == next((n for n in due if n), None) for _, due, got in found)
    assert len({got for *_, got in found}) > 3
    if asked:
        assert any(len(due) == 2 and due[0] and due[0] != due[1] for _, due, _ in found) and "saxophone" in {p.source for p in chosen(w, "voice")}


@pytest.mark.slow("two minutes of ten walks")
def test_pieces_as_long_as_they_fit_agree_better(songs):
    """Than others as long on average. They differ in length, and keep to bars and limits. Judged by those beside another song: to its own each agrees."""
    walks = {fit: [walk(songs, row=row, mix_fit=fit) for row in range(0, SONGS * BEATS, 9 * BEATS)] for fit in (True, False)}
    some = {fit: [p for w in found for p in chosen(w)] for fit, found in walks.items()}
    lengths = {fit: np.array([p.beats for p in pieces]) for fit, pieces in some.items()}
    assert lengths[True].mean() == pytest.approx(lengths[False].mean(), rel=0.12)
    others = {fit: [p for w in found for p in chosen(w) if not beside_its_own(w, p)] for fit, found in walks.items()}
    assert agreement(others[True]) > agreement(others[False]) + 0.02
    assert len(set(lengths[True])) > 4 and lengths[True].max() <= 2 * 8 / 0.35 + BAR and not (lengths[True] % BAR).any()
    check(songs, walk(songs), gaps=True)


@pytest.mark.slow("some minutes of five walks")
@pytest.mark.parametrize("beats", [8, 16])
def test_as_long_on_average_as_asked_for(songs, beats):
    """In beats, whatever `piece` says."""
    some = [p.beats for row in range(0, SONGS * BEATS, 13 * BEATS) for p in chosen(walk(songs, row=row, mix_beats=beats, piece=3.0, seconds=100))]
    assert np.mean(some) == pytest.approx(beats, rel=0.25)          # (the rule is the library's, not that of these songs)


def test_in_beats_or_in_seconds(songs):
    """A slow song and a fast one: as many beats, or as long."""
    pace = [np.median(songs.durations[a:a + BEATS]) for a in songs.offsets[:-1]]
    slow, fast = (int(songs.offsets[k]) for k in (np.argmax(pace), np.argmin(pace)))
    steady = dataclasses.replace(ALIKE, mix_steady=True)
    for changes, unit in ((dict(mix_beats=16), lambda w: 16), (dict(piece=8.0), lambda w: round(8 / w.plan.beat / BAR) * BAR)):
        walks = [walk(songs, steady, row=row, **changes) for row in (slow, fast)]
        assert [w.unit for w in walks] == [unit(w) for w in walks] and all({p.beats for p in chosen(w)} == {w.unit} for w in walks)
    assert walks[0].unit < walks[1].unit and walk(songs, mix="handover", mix_beats=16).unit == 16


def test_the_harmony_is_known_as_far_as_a_draft_goes(songs):
    """Each piece is chosen beside chords that are known, to the end of the walk."""
    w = PartsWalk(songs, 0, FIT, seconds=60)
    while not w.ended:
        before = dict(w.ends)
        for p in w._patch():
            if p.lane in ("bass", "voice") and p.on:
                assert before["rest"] >= min(p.on + ahead_of(w._mean(p.lane, p.on)), w.limit or 10 ** 9)
    assert {p.on + p.beats for lane in w.plan.lanes for p in w.laid if p.lane == lane} >= {w.limit}


def test_a_piece_ends_where_something_else_is_asked_for(songs):
    """And who is asked for plays in all of them from there on."""
    wishes = Wishes((Row("who", (Mark(0, "voice"), Mark(30, ""), Mark(50, "voice")), "voice"), Row("busy", (Mark(41, 0.5),), "bass")), 90.0)
    w = walk(songs, seconds=90, wishes=wishes)
    silent, again = (w.guide.beat_of(0, k) for k in (1, 2))
    tune = [(p.on, p.on + p.beats) for p in w.laid if p.lane == "voice"]
    assert silent in {b for _, b in tune} and again in {a for a, _ in tune} and not any(silent <= a < again for a, _ in tune)
    assert w.guide.beat_of(1, 0) in {p.on for p in w.laid if p.lane == "bass"}


def test_where_the_tempo_glides_pieces_are_short(songs):
    """Each is stretched as a whole, so its beats have to be near enough to each other."""
    glide = Wishes((Row("tempo", (Mark(0, 90, glide=True), Mark(30, 140))),), 60.0)
    w = walk(songs, seconds=60, wishes=glide, mix_steady=True, mix_stretch=0.05, mix_beats=24)
    spread = [np.ptp(np.log2(np.diff(w.plan.grid[p.on:p.on + p.beats + 1]))) for p in chosen(w)]
    assert 0.05 < max(spread) <= 2 * np.log2(1.05) + 0.01 and max(p.beats for p in chosen(w)) > 24


def test_a_cut_costs_the_same_however_long_the_piece_is(songs):
    """The worth of a piece counts for each of its beats; what its edges cost, once."""
    m = dataclasses.replace(songs, edge={"voice": np.full(len(songs.times), -20.0, np.float32)})
    for options, paid in ((FIT, {1.0}), (ALIKE, {0.5, 1.0, 2.0})):
        w = walk(m, options, mix_beats=16, seconds=20)
        cost = {n: float(w._beside_the_rest("voice", 24, n)[1]("voice", np.array([160]))[0]) for n in (8, 16, 32)}
        assert {round(n * cost[n] / (16 * cost[16]), 6) for n in cost} == paid and cost[16] < 0


def test_drums_are_not_judged_by_chords(songs):
    """Nor by notes, which the others are: they have none."""
    w = walk(songs, seconds=20)
    for lane in ("drums", "bass", "voice"):
        sounding, _, notes = w._beside_the_rest(lane, 16, 8)
        assert (sounding is None and notes is None) if lane == "drums" else sounding.shape == (8, 25)


def test_the_same_however_it_grows(songs):
    def pieces(w):
        return [(p.lane, p.on, p.beats, p.row, p.up) for p in w.plan.pieces]
    whole, parts = walk(songs, seconds=60), PartsWalk(songs, 0, FIT, seconds=60)
    while not parts.ended:
        parts.more(3)
    assert pieces(whole) == pieces(parts)


def test_planned_again_it_keeps_its_price(songs):
    """Up to where it goes on; the walk that there was keeps all of it."""
    w = walk(songs, seconds=90)
    had = list(w.price.had)
    new = w.again(Wishes((Row("busy", (Mark(50, 0.9),), "bass"),), 90.0))
    cut = new.ends["bass"]
    assert had and w.price.had == had and new.price.had == [x for x in had if x[0] < cut] != had
    new.more(90)
    assert new.ended and w.price.had == had and len(new.price.had) > len([x for x in had if x[0] < cut])


def test_where_nothing_fits_nobody_plays(songs):
    """Only the starting song has a voice: once all of it has been heard, the tune rests, and the walk goes on to its end."""
    level = {part: v.copy() for part, v in songs.level.items()}
    level["voice"][BEATS:] = level["voice"].min()
    w = walk(dataclasses.replace(songs, level=level), seconds=90)
    assert w.ended and not w.short and sum(p.beats for p in w.laid if p.lane == "voice") < w.limit
    check(songs, w, gaps=True)

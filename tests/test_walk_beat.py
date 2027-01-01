"""Walks that mix parts on the beats of the song that carries the harmony (M52): that song as recorded, the others laid on its beats,
the tempo from one song to the next, where a walk with a length ends, and its sound. The songs are those of `test_parts_walk`,
whose beats stray by some 1 % and whose tempos lie up to 19 % on either side of 120 BPM."""

import dataclasses

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.parts_walk import BAR, PartsPlan, PartsWalk, copied
from hz441.walk import WalkOptions
from test_parts_walk import BEATS, HAND, PATCH, STEADY, check, material, sounding  # noqa: F401 - a fixture

LIMIT = 0.12


@pytest.fixture(scope="module")
def songs():
    return material()


def walk(m, base=PATCH, seconds=60, row=0, length=None, **options):
    w = PartsWalk(m, row, dataclasses.replace(base, **options), seconds=length)
    w.more(seconds)
    return w


def own(m, row, beats):
    """How long a song's beats last."""
    return m.ends[row:row + beats] - m.times[row:row + beats]


def beats(w) -> np.ndarray:
    return np.diff(w.plan.grid)


# --- the plan's beats -----------------------------------------------------------------------------


def test_beats_and_times():
    steady, free = PartsPlan({}, 0.5), PartsPlan({}, 0.5, grid=[0.0, 0.4, 1.0, 1.5])
    assert [steady.when(k) for k in (0, 3)] == [0, 1.5] and [steady.beat_at(t) for t in (0, 0.7, 0.8, 40)] == [0, 1, 2, 80]
    assert [free.when(k) for k in (0, 3)] == [0, 1.5] and free.when(np.arange(3)).tolist() == [0.0, 0.4, 1.0]
    assert [free.beat_at(t) for t in (-1, 0, 0.19, 0.21, 0.69, 0.71, 1.5, 9)] == [0, 0, 0, 1, 1, 2, 3, 3]
    assert steady.laid(1, 2) == () and free.laid(1, 2) == pytest.approx((0, 0.6, 1.1))


# --- a patchwork ----------------------------------------------------------------------------------


@pytest.mark.parametrize("piece", [2.0, 4.0, 8.0])
def test_the_harmony_plays_as_recorded(songs, piece):
    """Every beat of it, and these are the walk's."""
    w = walk(songs, piece=piece)
    check(songs, w)
    lead = w.plan.lanes["rest"].pieces
    assert len(lead) > 2 and np.concatenate([own(songs, p.row, p.beats) for p in lead]) == pytest.approx(beats(w))
    assert all(p.length == pytest.approx(p.source_length) for p in lead)


def test_the_others_are_laid_on_its_beats(songs):
    """And none is planned further than these are known."""
    w = walk(songs)
    for lane in w.plan.lanes.values():
        for p in lane.pieces:
            assert np.array(p.laid) + p.at == pytest.approx(w.plan.when(np.arange(p.on, p.on + p.beats + 1)))
    assert max(w.ends.values()) == w.ends["rest"] == len(beats(w))


def test_the_tempo_steps_within_the_limit(songs):
    """From the last beats of one song to the next one's; with a smaller limit, by less."""
    def steps(limit):
        w = walk(songs, seconds=120, mix_stretch=limit, mix_keys=6)
        lead = w.plan.lanes["rest"].pieces
        return np.array([abs(np.log2(b.length / b.beats / np.mean(beats(w)[b.on - 2 * BAR:b.on]))) for b in lead[1:]])
    wide, near = steps(LIMIT), steps(0.04)
    assert len(wide) > 5 and wide.max() <= np.log2(1 + LIMIT) + 2e-3 and near.max() <= np.log2(1.04) + 2e-3
    assert wide.max() > np.log2(1.04)


def test_the_opening_voice_goes_on_over_the_next_harmony(songs):
    """The starting song's voice stays longest: its last beats are laid on those of the song that has the harmony by then."""
    w = walk(songs, piece=8.0)
    voice, (first, second) = w.plan.lanes["voice"].pieces[0], w.plan.lanes["rest"].pieces[:2]
    assert voice.track_id == first.track_id != second.track_id and voice.beats > first.beats
    n = voice.beats - first.beats
    assert np.diff(voice.laid)[:first.beats] == pytest.approx(own(songs, first.row, first.beats))
    assert np.diff(voice.laid)[first.beats:] == pytest.approx(own(songs, second.row, n))


def test_what_a_lane_plays_beat_by_beat(songs):
    """For Timelines: each beat of the walk has the row of the song that plays there, however long its beats are."""
    from types import SimpleNamespace

    from hz441.analysis.mixed_walk import _lane, beat_times, n_beats

    m = songs
    space = SimpleNamespace(rows=lambda tid: slice((tid - 100) * BEATS, (tid - 99) * BEATS),
                            segment_at=lambda tid, t: (tid - 100) * BEATS + int(np.searchsorted(m.times[(tid - 100) * BEATS:(tid - 99) * BEATS], t,
                                                                                             side="right")) - 1)
    w = walk(m, mix_stretch=0.4)
    n = n_beats(w.plan)
    assert n == min(w.ends.values()) and beat_times(w.plan).tolist() == w.plan.grid[:n + 1]
    for part in PARTS:
        rows = _lane(w.plan, part, space, lambda p: np.arange(BEATS) + (p.track_id - 100) * BEATS)
        assert rows.tolist() == np.concatenate([np.arange(p.row, p.row + p.beats) for p in w.plan.lanes[part].pieces])[:n].tolist()


def test_a_steady_walk_has_no_list(songs):
    w = walk(songs, STEADY)
    check(songs, w)
    assert w.plan.grid is None and not any(p.laid for p in w.plan.pieces) and len({p.length / p.beats for p in w.plan.pieces}) < 4
    assert walk(songs, mix_beat=1.0).plan.grid == walk(songs).plan.grid          # (a number that nobody asked for)


def test_a_lane_that_rests(songs):
    """Whoever plays the walk is told how far it is planned, on the walk's own beats."""
    w = walk(songs, mix_tune="")
    check(songs, w, gaps=True)
    assert w.plan.length == pytest.approx(w.time) and w.time >= 60 and w.time in w.plan.grid


def test_another_piece_keeps_the_beats(songs):
    """Also one for the harmony: the rest of the walk stays where it is."""
    w = walk(songs, mix_stretch=0.2, mix_keys=6, no_repeat=2)
    grid = list(w.plan.grid)
    for lane in PARTS:
        old = w.plan.lanes[lane].pieces[2]
        new = w.another(old)
        assert new is not None and (new.on, new.at, new.length, new.laid) == (old.on, old.at, old.length, old.laid), lane
        assert w.plan.change(old, new)
    assert w.plan.grid == grid
    check(songs, w)
    w.more(30)
    assert w.plan.grid[:len(grid)] == grid and len(w.plan.grid) > len(grid)


@pytest.mark.parametrize("seed", [1, 4])
def test_another_piece_fits_the_tempo_there(songs, seed):
    """That of the walk by then, and not that of its start, from which it has gone away further than a piece may be stretched."""
    w, most = walk(songs, seconds=240, mix_keys=6, no_repeat=2, mix_stretch=0.06, mix_fit=False, seed=seed), np.log2(1.06)
    far = [p for part in PARTS for p in w.plan.lanes[part].pieces if abs(np.log2(p.length / p.beats / w.plan.beat)) > most]
    found = [new for new in map(w.another, far) if new is not None]
    assert len(found) > 20 and max(abs(np.log2(p.source_length / p.length)) for p in found) <= most + 2e-3


def test_a_copy_does_not_grow(songs):
    w = walk(songs, seconds=20)
    seen, known = copied(w.plan), len(w.plan.grid)
    w.more(30)
    assert len(seen.grid) == known < len(w.plan.grid) and copied(walk(songs, STEADY, seconds=20).plan).grid is None


# --- a handover -----------------------------------------------------------------------------------


@pytest.mark.parametrize("piece", [4.0, 8.0])
def test_a_handover_passes_the_tempo_on(songs, piece):
    """Outside the changes each song plays as recorded; in one, every beat lies a little nearer to the next song's."""
    w = walk(songs, HAND, seconds=30 * piece, piece=piece)
    check(songs, w)
    drums, now, passed = w.plan.lanes["drums"].pieces, np.log2(beats(w)), 0
    for a, b, c in zip(drums, drums[1:], drums[2:]):
        k = np.arange(b.on, b.on + w.change)
        k = k[k < len(now)]
        before, after = (np.log2(own(songs, p.row + k[0] - p.on, len(k))) for p in (a, b))
        share = (now[k] - before) / (after - before)
        if abs(np.mean(after - before)) > 0.03:                     # (else the beats' own straying covers it)
            inside = share[share < 1 - 1e-9]                        # (the first may be those of the change before)
            assert len(inside) >= w.change - BAR and (np.diff(inside) > 0).all() and inside.min() > 0
            passed += 1
        first = own(songs, b.row, 2 * w.unit + w.change + 2 * BAR).mean()
        assert abs(np.log2(first / own(songs, a.row + b.on - a.on, w.change).mean())) <= np.log2(1 + LIMIT) + 2e-3
        alone = np.arange(b.on + w.change + BAR, c.on)
        assert 2 ** now[alone] == pytest.approx(own(songs, b.row, c.on - b.on)[alone - b.on])
    assert passed > 1


def test_a_handover_to_the_last_song(songs):
    """Nobody follows: the song plays on to its end, as recorded."""
    w = PartsWalk(songs, 0, HAND, pool=[100])
    w.more(300)
    check(songs, w)
    assert w.ended and beats(w) == pytest.approx(own(songs, w.row, len(beats(w)))) and len(beats(w)) == max(w.ends.values())


# --- its end --------------------------------------------------------------------------------------


@pytest.mark.parametrize("base", [PATCH, HAND])
@pytest.mark.parametrize("length", [7, 20, 45, 60, 100])
def test_it_ends_in_time(songs, base, length):
    """At a bar near the length asked for, every lane together, faded over its last bars; the same however it is grown."""
    w = walk(songs, base, seconds=300, length=length)
    check(songs, w)
    assert w.ended and not w.short and abs(w.plan.length - length) < 2.5 and w.limit % BAR == 0
    assert {lane.pieces[-1].on + lane.pieces[-1].beats for lane in w.plan.lanes.values()} == {w.limit}
    fades = w.limit - np.minimum(2 * BAR, w.limit)
    for p in w.plan.pieces:
        inside = p.on + p.beats > fades
        assert (p.fade != (0.0, 0.0)) == inside
        if inside:
            assert p.fade == pytest.approx(((p.on - fades) / (2 * BAR), (p.on + p.beats - fades) / (2 * BAR)))
    steps = PartsWalk(songs, 0, w.options, seconds=length)
    for _ in range(40):                                             # as the panel does
        if (left := length - steps.time) > 1e-6:
            steps.more(min(5, left))
    assert steps.ended and [(p.lane, p.row, p.on, p.beats, p.fade) for p in steps.plan.pieces] == [
        (p.lane, p.row, p.on, p.beats, p.fade) for p in w.plan.pieces]


@pytest.mark.parametrize("base", [PATCH, HAND])
def test_it_is_planned_to_its_end(songs, base):
    """Once as long as was asked for, there is nothing left to plan, though the bar it ends on may come a little later."""
    later = 0
    for seed in range(12):
        w = PartsWalk(songs, seed * BEATS, dataclasses.replace(base, piece=1.0, seed=seed), seconds=20)
        while w.time < 20 - 1e-6 and not w.ended:
            w.more(min(3, 20 - w.time))
        assert w.ended and min(w.ends.values()) == w.limit, seed
        later += w.plan.length > 20
    assert later
    w = PartsWalk(songs, 0, base, seconds=20)                       # by however much
    w._end_on(60)
    w.more(20)
    assert w.ended and w.plan.length > 25


@pytest.mark.parametrize("known, limit", [(30, 40), (36, 40), (60, 40), (80, 40)])
def test_the_bar_it_ends_on(songs, known, limit):
    """The one nearest to the length: by the beats there are, or, near the end, as many more like the last ones as fit. Here
    beats of half a second, but a whole one from the 40th on."""
    w = PartsWalk(songs, 0, HAND, seconds=20.4)
    w.plan.grid = np.concatenate([[0], np.cumsum(np.where(np.arange(known) < 40, 0.5, 1.0))]).tolist()
    w._see_the_end(0, 0.5)
    assert w.limit == (limit if known > 32 else None)


def test_an_endless_walk_has_no_end(songs):
    w = walk(songs, seconds=60)
    assert w.limit is None and not w.ended and not any(p.fade != (0.0, 0.0) for p in w.plan.pieces)


# --- its sound ------------------------------------------------------------------------------------


def test_the_harmony_sounds_as_recorded(sounding):  # noqa: F811
    """The starting song's rest, bit by bit; and another's, where neither its key nor its tuning is moved."""
    from hz441.audition import SR, decode_excerpt
    from hz441.parts_sound import HEADROOM, render_parts

    m, sound = sounding
    m = dataclasses.replace(m, tuning=np.zeros_like(m.tuning))
    w = walk(m, seconds=30, mix_keys=0)
    for p in w.plan.lanes["rest"].pieces[:2]:
        a, n = 0.2, int((p.length - 0.4) * SR)
        got = render_parts(w.plan, sound, (p.at + a, p.at + a + n / SR), parts=["rest"])[:, 0]
        want = decode_excerpt(str(sound(p.track_id, "rest")), p.start + a, n / SR).astype(np.float32)[:, 0] / 32768
        want = want * HEADROOM * 10 ** (p.gain_db / 20)
        n = min(len(got), len(want))
        off = min(np.abs(got[max(0, s):n + min(0, s)] - want[max(0, -s):n - max(0, s)]).max() for s in (-1, 0, 1))      # (a sample's rounding)
        assert off < 0.02 * np.abs(want).max(), p.at


def test_a_default_walk_follows():
    assert not WalkOptions().mix_steady and PartsWalk(material(), BEATS, PATCH).follows

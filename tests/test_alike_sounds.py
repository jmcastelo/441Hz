"""Walks that mix parts from songs that sound alike (`WalkOptions.mix_alike`, M52): how unlike two passages sound, who is compared
with whom, and the walks that come of it. The songs are those of `test_parts_walk`, of two kinds of sound."""

import dataclasses

import numpy as np
import pytest

from hz441.parts import PARTS
from hz441.parts_walk import BAR, PartsWalk
from test_parts_walk import BEATS, HAND, PATCH, SONGS, STEADY, STEADY_HAND, check, material

OTHERS = ("drums", "bass", "voice")


def two_kinds(seed=0):
    """Songs that sound one way or the other, whatever their chords: they lie about two points in each of two blocks, of which the
    second has numbers a hundred times as large."""
    rng = np.random.default_rng(seed)
    kind = np.repeat(rng.permutation(np.arange(SONGS) % 2), BEATS)
    x = np.stack([kind + rng.normal(0, 0.2, len(kind)), rng.normal(0, 0.2, len(kind))], 1).astype(np.float32)
    return material(sound=[(x, 1.0), (100 * x[:, ::-1].copy(), 100.0)]), kind


@pytest.fixture(scope="module")
def kinds():
    return two_kinds()


def walk(m, base=PATCH, seconds=60, row=0, **options):
    w = PartsWalk(m, row, dataclasses.replace(base, **options))
    w.more(seconds)
    return w


def beat_by_beat(w, part) -> np.ndarray:
    """The rows a lane plays."""
    return np.concatenate([np.arange(p.row, p.row + p.beats) for p in w.plan.lanes[part].pieces])


def follows_kind(w, kind, part) -> float:
    """How often a lane, once it has left the starting song, plays a song of the harmony's kind."""
    n = min(len(beat_by_beat(w, lane)) for lane in (part, "rest"))
    first = w.plan.lanes[part].pieces[0].beats
    return float(np.mean(kind[beat_by_beat(w, part)[first:n]] == kind[beat_by_beat(w, "rest")[first:n]]))


def pieces(w):
    return [(p.lane, p.row, p.beats, p.up) for p in w.plan.pieces]


# --- how unlike two passages sound ----------------------------------------------------------------


def test_unlike_is_the_share_of_pairs_that_are_nearer(kinds):
    """Counted here one by one, against distances measured plainly, in blocks that say different things."""
    rng = np.random.default_rng(3)
    x, y = (rng.normal(0, 1, (len(kinds[1]), d)).cumsum(0).astype(np.float32) / 40 for d in (3, 2))
    m = dataclasses.replace(kinds[0], sound=[(x, 2.0), (100 * y, 50.0)])
    rows, s = np.arange(40, 52), np.array([0, 40, 164, 800, 2400, 6000])

    def apart(a, n, b):
        return np.mean([np.linalg.norm(x[a:a + n].mean(0) - x[b].mean(0)) / scale for x, scale in m.sound])
    starts = m.windows(4 * BAR)[0]
    a, b = np.random.default_rng(1).choice(starts, (2, 20_000))
    usual = np.array([apart(i, 16, np.arange(j, j + 16)) for i, j in zip(a[:4000], b[:4000])])
    assert m._apart(s, 12, [x[rows].mean(0) for x, _ in m.sound]) == pytest.approx([apart(i, 12, rows) for i in s], rel=1e-3, abs=1e-6)
    due = [np.mean(usual < apart(i, 12, rows)) for i in s]
    assert m.unlike(s, 12, rows) == pytest.approx(due, abs=0.03) and due[1] == 0 and np.ptp(due) > 0.3


def test_the_same_passage_and_the_other_kind(kinds):
    m, kind = kinds
    s = m.windows(16)[0]
    u = m.unlike(s, 16, np.arange(s[3], s[3] + 16))
    near = kind[s] == kind[s[3]]
    assert u[3] == 0 and u[near].max() < 0.5 < u[~near].min() and u.max() <= 1


@pytest.mark.parametrize("passages", [0, 1])
def test_a_library_with_hardly_a_passage(kinds, passages):
    m, _ = kinds
    lone = dataclasses.replace(m, sure=(np.arange(len(m.times)) < passages).astype(float))
    assert len(lone.windows(16)[0]) == passages and lone.unlike(np.array([0]), 16, np.arange(16)).tolist() == [0]


# --- who is compared with whom --------------------------------------------------------------------


@pytest.mark.parametrize("base", [PATCH, STEADY])
def test_who_plays_together_is_of_one_kind(kinds, base):
    m, kind = kinds
    w, whatever = walk(m, base, seconds=120, mix_alike=1.0), walk(m, base, seconds=120, mix_alike=0.0)
    check(m, w)
    for part in OTHERS:
        assert follows_kind(w, kind, part) > 0.95, part
    assert np.mean([follows_kind(whatever, kind, part) for part in OTHERS]) < 0.75


def test_the_harmony_goes_on_as_it_was(kinds):
    """Its next song sounds like what it has just played: the walk stays with the kind it starts with. (Mostly: how well others could go with it counts too.)"""
    m, kind = kinds
    for row in (int(np.flatnonzero(kind == k)[0]) for k in (0, 1)):
        assert (kind[beat_by_beat(walk(m, row=row, seconds=120, mix_alike=1.0, seed=2), "rest")] == kind[row]).all()
    assert 0.2 < np.mean(kind[beat_by_beat(walk(m, seconds=120, mix_alike=0.0), "rest")]) < 0.8


@pytest.mark.parametrize("base", [HAND, STEADY_HAND])
def test_a_handover_goes_to_a_song_that_sounds_alike(kinds, base):
    m, kind = kinds
    w = walk(m, base, seconds=120, mix_alike=1.0)
    check(m, w)
    assert len(w.plan.songs()) > 4 and (kind[beat_by_beat(w, "rest")] == kind[0]).all()
    assert len(set(kind[beat_by_beat(walk(m, base, seconds=120, mix_alike=0.0), "rest")])) == 2


def compared(w, act) -> list[list[int]]:
    """The rows that pieces are compared with while the walk does something."""
    asked, beside = [], w._beside
    w._beside = lambda rows, beats: asked.append(rows.tolist()) or beside(rows, beats)
    act()
    del w._beside
    return asked


@pytest.mark.parametrize("base", [PATCH, STEADY])
@pytest.mark.parametrize("fit", [False, True])
def test_each_piece_beside_what_sounds_with_it(kinds, base, fit):
    """The drums, the bass and the tune beside what the harmony plays in the same beats; the harmony beside its last two bars. To find how long a
    piece fits, others are compared as well; and the drums are found before it is known how long they stay."""
    w = PartsWalk(kinds[0], 0, dataclasses.replace(base, mix_fit=fit))
    asked = compared(w, lambda: w.more(60))
    lead = beat_by_beat(w, "rest").tolist()
    later = [p for p in w.plan.pieces if p.at > 0]
    due = [lead[p.on - 2 * BAR:p.on] if p.lane == "rest" else lead[p.on:p.on + (2 * BAR if fit and p.lane == "drums" else p.beats)] for p in later]
    if fit:
        began = [beats[:2 * BAR] for beats in asked]
        assert all(beats in (began if p.lane == "drums" else asked) for p, beats in zip(later, due)) and len(asked) > 3 * len(due) > 60
    else:
        assert len(due) > 20 and sorted(asked) == sorted(due)


@pytest.mark.parametrize("base", [HAND, STEADY_HAND])
def test_the_next_song_beside_the_one_it_comes_in_over(kinds, base):
    """What that one plays, or would play, during the change."""
    w = PartsWalk(kinds[0], 0, base)
    asked, drums = compared(w, lambda: w.more(60)), w.plan.lanes["drums"].pieces
    assert len(drums) > 4
    for p in drums[:-1]:
        assert list(range(p.row + p.beats, p.row + p.beats + w.change)) in asked


@pytest.mark.parametrize("part", OTHERS)
def test_another_piece_beside_the_harmony_there(kinds, part):
    w = walk(kinds[0], seconds=90)
    old = w.plan.lanes[part].pieces[3]
    assert compared(w, lambda: w.another(old)) == [beat_by_beat(w, "rest")[old.on:old.on + old.beats].tolist()]


def test_another_piece_for_the_harmony_beside_all_the_others(kinds):
    """In its beats, and no beat more."""
    w = walk(kinds[0], seconds=90)
    old = w.plan.lanes["rest"].pieces[2]
    due = np.concatenate([beat_by_beat(w, part)[old.on:old.on + old.beats] for part in OTHERS])
    (asked,) = compared(w, lambda: w.another(old))
    assert sorted(asked) == sorted(due.tolist())


def test_the_rows_the_harmony_plays(kinds):
    """What the others are compared with, beat by beat; also after another piece took a place in it."""
    m, _ = kinds
    w = walk(m)
    lead = beat_by_beat(w, "rest")
    assert w.carried.tolist() == lead.tolist()
    old = w.plan.lanes["rest"].pieces[1]
    new = w.another(old)
    w.plan.change(old, new)
    assert new.row != old.row and w.carried.tolist() == beat_by_beat(w, "rest").tolist()


@pytest.mark.parametrize("part", PARTS)
def test_another_piece_sounds_like_what_is_there(kinds, part):
    """The harmony's like the others', which stay; and the others' like the harmony's. (Any tempo may come: enough songs are left.)"""
    m, kind = kinds
    w, found = walk(m, seconds=120, mix_alike=1.0, mix_stretch=0.4), []
    for old in w.plan.lanes[part].pieces[1:6]:
        new = w.another(old)
        beside = kind[beat_by_beat(w, "bass" if part == "rest" else "rest")[old.on:old.on + old.beats]]
        found += [] if new is None or not len(beside) else [np.mean(beside == kind[new.row])]
    assert len(found) > 2 and np.mean(found) > 0.95


# --- how much, and when not -----------------------------------------------------------------------


@pytest.mark.parametrize("base", [PATCH, HAND, STEADY])
def test_off_or_not_known_it_changes_nothing(kinds, base):
    m, _ = kinds
    bare = dataclasses.replace(m, sound=[])
    plain = pieces(walk(bare, base, mix_alike=0.0))
    assert plain == pieces(walk(m, base, mix_alike=0.0)) == pieces(walk(bare, base, mix_alike=1.0)) != pieces(walk(m, base, mix_alike=1.0))


@pytest.mark.slow("plans a walk for each weight")
def test_the_more_it_counts_the_more_alike(kinds):
    """And the less the chords do."""
    m, _ = kinds

    def of(alike):
        u, agreement = [], []
        for row in range(0, 10 * BEATS, BEATS):
            w = walk(m, row=row, mix_alike=alike)
            for p in (p for part in ("bass", "voice") for p in w.plan.lanes[part].pieces[1:]):
                u.append(m.unlike(np.array([p.row]), p.beats, w.carried[p.on:p.on + p.beats])[0])
                agreement.append(1 - p.distance)
        return np.mean(u), np.mean(agreement)
    (u0, a0), (u1, _), (u2, a2) = of(0.0), of(0.3), of(1.0)
    assert u0 > u1 + 0.05 and u1 > u2 and a0 > a2


def test_drums_need_the_harmony_first(kinds):
    """With a steady beat too, where they would otherwise be planned before it."""
    m, _ = kinds
    w = PartsWalk(m, 0, dataclasses.replace(STEADY, mix_alike=1.0))
    for _ in range(40):
        w._patch()
        assert w.ends["drums"] <= w.ends["rest"]


def test_grown_in_steps_it_is_the_same(kinds):
    """Also if the plan gets the pieces later."""
    m, _ = kinds
    for base in (PATCH, HAND, STEADY):
        steps = PartsWalk(m, 0, base)
        for _ in range(10):
            steps.plan.extend(steps.more(5, extend=False))
        once, grown = ([(p.lane, p.row) for p in w.plan.pieces if p.at < 40] for w in (walk(m, base, seconds=50), steps))
        assert once == grown

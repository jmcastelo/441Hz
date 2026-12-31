"""Walks and song walks (no GUI)."""

import dataclasses
import json

import numpy as np
import pytest

from helpers import ids_by_label


@pytest.mark.slow("plans many walks")
def test_walk(project):
    from hz441.audition import SR
    from hz441.shadow import render_shadow
    from hz441.walk import PRESETS, Walker, WalkOptions, describe

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    tracks = project.tracks()
    walker = Walker(emb, tracks, project.walk_blocks(emb))
    low = emb.rows(ids["low"])

    def check(plan, options):
        pieces = plan.pieces
        assert pieces
        t = 0.0
        rows = []
        for p in pieces:
            assert abs(p.at - t) < 1e-6 and p.length > 0 and p.beats >= 1     # one after another
            r = range(p.row, p.row + p.beats)
            song = emb.rows(p.track_id)
            assert song.start <= p.row and p.row + p.beats <= song.stop         # within one song
            assert not emb.silent[list(r)].any()                                 # never silence
            rows += list(r)
            t += p.length
        assert len(rows) == len(set(rows))                                       # no beat twice
        return pieces

    # Look ahead: leaving "low", the best continuation is its copy at the next beat (distance 0).
    o = WalkOptions(piece=2.0, look_back=0, look_ahead=2, variety=1, no_repeat=0, other_songs=True)
    plan = walker.walk(low.start + 2, o, seconds=6.0)
    pieces = check(plan, o)
    a, b = pieces[0], pieces[1]
    assert b.track_id == ids["low_copy"] and abs(b.start - (a.start + a.length)) < 0.05 and b.distance < 1e-3
    assert all(x.track_id != y.track_id for x, y in zip(pieces, pieces[1:]))     # other songs only

    # Pieces by length: between half and twice it, shorter only where the song (or its
    # sound, or its run before a beat played) ends; their median near it.
    def within(pieces, length):
        return np.mean([0.5 * length - 1e-6 <= p.length <= 2.0 * length + 1e-6 for p in pieces])

    o = WalkOptions(piece=1.0, look_back=1, no_repeat=2)
    pieces = check(walker.walk(low.start, o, seconds=20.0), o)
    assert within(pieces, 1.0) >= 0.8 and max(p.length for p in pieces) <= 2.0 + 1e-6
    # No repeats: a song is not jumped to within the last two pieces.
    songs = [p.track_id for p in pieces]
    assert all(songs[i] not in songs[max(1, i - 2):i] for i in range(1, len(songs)))

    o = WalkOptions(piece=2.0, no_repeat=2)
    pieces = check(walker.walk(low.start, o, seconds=20.0), o)
    assert within(pieces, 2.0) >= 0.6 and max(p.length for p in pieces) <= 4.0 + 1e-6   # (few songs: runs
    assert 1.0 <= np.median([p.length for p in pieces]) <= 4.0                          # meet played beats)
    # Regularity keeps the lengths nearer the length: their spread (of log2 lengths) narrows.
    def spread(regularity):
        ls = [p.length for seed in range(4) for p in walker.walk(
            low.start, dataclasses.replace(o, seed=seed, regularity=regularity), seconds=40.0).pieces[:-1]]
        return np.mean(np.log2(np.array(ls) / 2.0) ** 2)
    assert spread(1.0) < spread(0.0)

    # Endless: planned in stretches, it is the same walk as planned at once.
    o = WalkOptions(piece=2.0, variety=3, seed=5, no_repeat=2)
    once = walker.walk(low.start, o, seconds=24.0).pieces
    w = walker.start(low.start, o)
    for _ in range(4):
        w.more(6.0)
    n = min(len(once), len(w.plan.pieces))
    assert n > 3 and [(p.row, p.beats) for p in once[:n]] == [(p.row, p.beats) for p in w.plan.pieces[:n]]
    assert w.plan.pieces[-1].at + w.plan.pieces[-1].length >= 24.0 or w.ended
    # Seeds: the same seed walks the same way, another one (with variety) differently.
    other = walker.walk(low.start, dataclasses.replace(o, seed=6), seconds=24.0).pieces
    assert [(p.row, p.beats) for p in other] != [(p.row, p.beats) for p in once]

    # A silent start begins at the first sound; every preset walks.
    quiet = emb.rows(ids["quiet_intro"])
    plan = walker.walk(quiet.start, PRESETS["Drift"], seconds=10.0)
    assert not emb.silent[plan.pieces[0].row] and plan.pieces[0].start >= 3.5
    for preset in PRESETS.values():
        check(walker.walk(low.start, preset, seconds=10.0), preset)
    text = describe(plan, emb, project.label)
    assert "pieces from" in text and "(start)" in text

    # Rendered by the shadow's code.
    paths = {t: tracks[t].path for t in tracks}
    end = plan.pieces[-1].at + plan.pieces[-1].length
    audio = render_shadow(plan, paths, (0.0, end))
    assert abs(len(audio) / SR - end) < 0.01 and np.isfinite(audio).all() and np.abs(audio).max() > 0.01


def test_walk_keeping(project):
    """A walk resumed from its pieces goes on as it did; a re-roll jumps elsewhere; a removed piece
    leaves the others one after another; a recipe gives the same pieces back."""
    from hz441.walk import (OLD_BEAT, Walker, WalkOptions, from_recipe, old_piece, recipe_notes, recipe_options,
                            remove, to_recipe)

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    tracks = project.tracks()
    walker = Walker(emb, tracks, project.walk_blocks(emb))
    low = emb.rows(ids["low"])
    o = WalkOptions(piece=2.0, variety=1, no_repeat=2, plan_ahead=0)    # (planned ahead, a jump need not be the best alone)
    walk = walker.start(low.start, o)
    walk.more(30.0)
    pieces = walk.plan.pieces
    assert len(pieces) > 4
    key = [(p.row, p.beats) for p in pieces]

    # Resumed from the first three: the jump after them (variety 1: the best) is the same one.
    w = walker.resume(pieces[:3], o)
    assert [(p.row, p.beats) for p in w.plan.pieces] == key[:3] and abs(w.time - pieces[3].at) < 1e-6
    assert w.next_row == pieces[3].row
    w.more(6.0)
    assert w.plan.pieces[3].row == pieces[3].row
    # The jump picked anew is steered like the others: here by the bar and by the way the walk heads.
    for steered in (dataclasses.replace(o, bar=0.0), dataclasses.replace(o, momentum=1.0)):
        ps = walker.walk(low.start, steered, 30.0).pieces
        assert [walker.resume(ps[:k], steered).next_row for k in (2, 3, 4)] == [ps[k].row for k in (2, 3, 4)]
    # Re-rolled: another destination, never a beat already played.
    w = walker.resume(pieces[:3], o, avoid=[pieces[3].row], attempt=1)
    assert w.next_row not in (-1, pieces[3].row)
    w.more(10.0)
    rows = [r for p in w.plan.pieces for r in range(p.row, p.row + p.beats)]
    assert len(rows) == len(set(rows))

    # Removed: re-timed one after the other, the next junction unknown.
    kept = remove(pieces, 2)
    w = walker.resume(kept, o)
    t = 0.0
    for p in w.plan.pieces:
        assert abs(p.at - t) < 1e-6
        t += p.length
    assert len(w.plan.pieces) == len(pieces) - 1 and np.isnan(w.plan.pieces[2].distance)
    assert remove(pieces, 0)[0].distance == 0.0

    # A recipe: JSON and back, the same pieces and options; missing songs reported.
    data = json.loads(json.dumps(to_recipe(walk.plan, o, tracks, space="all", pool="all")))
    assert recipe_options(data) == o and data["space"] == "all"
    back, missing = from_recipe(data, emb, tracks)
    assert not missing and [(p.row, p.beats, p.track_id) for p in back] == [
        (p.row, p.beats, p.track_id) for p in pieces]
    assert all(abs(a.at - b.at) < 1e-6 and abs(a.length - b.length) < 1e-9 for a, b in zip(back, pieces))
    data["pieces"][1] = dict(data["pieces"][1], track_id=99999, path="/nowhere.mp3", label="Gone")
    assert data["pieces"][1]["sound"] and not from_recipe(data, emb, tracks)[1]                            # known by its sound
    data["pieces"][1]["sound"] = "that of another song"
    back, missing = from_recipe(data, emb, tracks)
    assert missing == ["Gone"] and len(back) == len(pieces) - 1
    moved = dict(data, pieces=[dict(d, track_id=-5, sound="") for d in data["pieces"][2:3]])     # found by path
    assert from_recipe(moved, emb, tracks)[0][0].track_id == pieces[2].track_id
    with pytest.raises(ValueError):
        recipe_options({"441hz": "shadow"})
    assert recipe_options(dict(data, options=dict(data["options"], future=1))) == o
    assert json.loads(json.dumps(dataclasses.asdict(o))) == data["options"]
    # Weights kept: as (block, weight) pairs in the blocks' order.
    weighted = dataclasses.replace(o, weights=(("harmony", 2.0), ("timbre", 0.5)))
    data = json.loads(json.dumps(to_recipe(walk.plan, weighted, tracks)))
    assert recipe_options(data) == weighted and data["version"] == 2 and not recipe_notes(data)
    # A version 1 recipe (pieces in beats, a groove share, a threshold): its pieces as they are, its
    # options converted for planning on (its pieces' median length, Present, quiet landings off as it
    # was made); the threshold noted as dropped.
    v1 = json.loads(json.dumps(to_recipe(walk.plan, o, tracks)))
    v1["version"] = 1
    v1["options"] = {k: v for k, v in v1["options"].items() if k not in ("piece", "regularity", "quiet", "weights")}
    v1["options"].update(pieces="adaptive", min_piece=2, max_piece=6, threshold=0.3, groove=0.25)
    old = recipe_options(v1)
    assert old.piece == round(float(np.median([p.length for p in pieces])), 2)
    assert old.quiet == 0.0 and old.weights == () and old.look_back == o.look_back
    assert "threshold" in recipe_notes(v1)[0]
    back, missing = from_recipe(v1, emb, tracks)
    assert not missing and [(p.row, p.beats) for p in back] == key
    w = walker.resume(back, old)
    w.more(10.0)
    assert len(w.plan.pieces) > len(back)
    assert old_piece({"pieces": "fixed", "every": 4}, []) == round(4 * OLD_BEAT, 2)
    assert old_piece({"pieces": "adaptive", "min_piece": 4, "max_piece": 16}, []) == round(8 * OLD_BEAT, 2)


@pytest.mark.slow("plans many walks")
def test_walk_steering(project, monkeypatch):
    """Journeys reach their goals in order and end there; routes are never worse at their worst
    junction than going straight; the anchor keeps a walk nearer; steered walks keep the rules."""
    from hz441 import walk as W
    from hz441.walk import ARRIVAL_BEATS, Walker, WalkOptions, rows_near, song_rows

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))
    low = emb.rows(ids["low"])
    o = WalkOptions(piece=1.5, variety=1, no_repeat=1)

    def rows_of(plan):
        rows = [r for p in plan.pieces for r in range(p.row, p.row + p.beats)]
        assert len(rows) == len(set(rows))
        return rows

    # To a song: it arrives there, plays a little of it and ends.
    w = walker.start(low.start + 2, o, goals=[song_rows(emb, ids["high"])])
    w.more(600.0)
    ps = w.plan.pieces
    assert w.journey and w.reached == 1 and w.ended and not w.goals
    assert ps[-1].track_id == ids["high"] and ps[-1].beats <= ARRIVAL_BEATS
    assert all(p.track_id != ids["high"] for p in ps[:-1])
    rows_of(w.plan)
    # The route costs no more than going straight there (worst junction plus time).
    def cost(w):
        return max(p.distance for p in w.plan.pieces[1:]) + W.TIME_COST * w.plan.pieces[-1].at
    monkeypatch.setattr(W, "MAX_JUMPS", 1)
    straight = walker.start(low.start + 2, o, goals=[song_rows(emb, ids["high"])])
    straight.more(600.0)
    monkeypatch.undo()
    assert len(straight.plan.pieces) == 2 and cost(w) <= cost(straight) + 1e-9
    assert walker.has_map(o)
    # All cuts at once: the same best jump and score as one cut at a time.
    goal = song_rows(emb, ids["high"])
    rng = np.random.default_rng(1)
    played = np.zeros(len(emb.times), bool)
    for opts in (o, dataclasses.replace(o, look_back=0, look_ahead=1), dataclasses.replace(o, look_back=8, look_ahead=4)):
        cuts = []
        for q in rng.choice(np.arange(low.start + 2, low.stop - 2), 12, replace=False).tolist():
            cuts.append((q, list(range(max(low.start, q - int(rng.integers(0, 10))), q + 1))))
        bc, bs = walker.jumps_into_many(cuts, goal, opts)
        for (q, hist), c, v in zip(cuts, bc, bs):
            cc, sc = walker.jumps_into(q, hist, goal, opts, played)
            assert c == cc[np.argmin(sc)] and abs(v - sc.min()) < 1e-5     # (float32 coordinates)
    # The journey keeps the walk's pieces (here 1 s: at most 2 s) until it arrives; the piece before
    # the jump into the goal may wait for it, up to `INTO_WINDOWS` windows' span (0.5 + 3 × 1.5 s).
    f = dataclasses.replace(o, piece=1.0)
    wf = walker.start(low.start + 2, f, goals=[song_rows(emb, ids["high"])])
    wf.more(600.0)
    ps = wf.plan.pieces
    assert wf.reached == 1 and all(p.length <= 2.0 + 1e-6 for p in ps[:-2]) and ps[-2].length <= 5.0 + 1e-6
    # Through a waypoint, then a song: within a few beats of the waypoint, then there.
    mixed = emb.rows(ids["mixed"])
    way = (mixed.start + mixed.stop) // 2
    w = walker.start(low.start + 2, o, goals=[rows_near(emb, way), song_rows(emb, ids["high"])])
    w.more(600.0)
    ps = w.plan.pieces
    assert w.reached == 2 and ps[-1].track_id == ids["high"]
    near = set(rows_near(emb, way).tolist())
    assert any(p.row in near for p in ps) and abs(min(abs(p.row - way) for p in ps if p.row in near)) <= W.WAYPOINT_BEATS
    # A re-roll keeps the journey going to the goals not reached yet.
    i = next(k for k, p in enumerate(ps) if p.row in near)
    r = walker.resume(ps[:i], o, avoid=[ps[i].row], goals=[rows_near(emb, way), song_rows(emb, ids["high"])])
    r.more(600.0)
    assert r.ended and r.plan.pieces[-1].track_id == ids["high"] and r.reached + r.missed == 2
    # Resumed after its arrival, a journey stays ended.
    assert walker.resume(ps, o, goals=[rows_near(emb, way), song_rows(emb, ids["high"])]).ended

    # The anchor (to "low"): more of the walk in "low" and its copy than without.
    o = WalkOptions(piece=1.0, look_back=1, variety=3, seed=3, no_repeat=1)
    def share_low(options):
        w = walker.start(low.start, options, anchor=song_rows(emb, ids["low"]))
        w.more(40.0)
        rows_of(w.plan)
        beats = [(p.track_id in (ids["low"], ids["low_copy"])) * p.beats for p in w.plan.pieces]
        return sum(beats) / sum(p.beats for p in w.plan.pieces)
    assert share_low(dataclasses.replace(o, anchor=1.0)) >= share_low(o)
    # Momentum: the walk keeps the rules.
    w = walker.start(low.start, dataclasses.replace(o, momentum=1.0))
    w.more(30.0)
    assert len(w.plan.pieces) > 5
    rows_of(w.plan)

    # Palette: free until the walk has played the palette's size in states, then a cost for unplayed
    # ones. The size by default: the median of the states the space's songs play.
    st = emb.states
    per_song = [len(np.unique(st[emb.rows(t)][st[emb.rows(t)] >= 0])) for t in emb.track_ids]
    assert W.song_states(emb) == int(round(np.median([n for n in per_song if n])))
    assert walker.palette_size(o) == W.song_states(emb) > 0
    assert walker.palette_size(dataclasses.replace(o, palette_size=5)) == 5
    w = walker.start(low.start, dataclasses.replace(o, palette=1.0, palette_size=1))
    c = np.array([low.start + 4, emb.rows(ids["high"]).start + 4])
    w.state_counts[:] = 0
    assert not w._palette_cost(c).any()                         # nothing played yet: free
    w.state_counts[:] = 1
    w.state_counts[st[emb.rows(ids["high"])][st[emb.rows(ids["high"])] >= 0]] = 0     # all but high's states
    cost = w._palette_cost(c)
    assert cost[1] > cost[0] and 0.0 <= cost.min() and cost.max() <= 1.0
    # A walk with a palette plays no more sound states than one without, and keeps the rules.
    def states_used(options):
        w = walker.start(low.start, options)
        w.more(40.0)
        rows = rows_of(w.plan)
        assert w.state_counts.sum() == (st[rows] >= 0).sum()       # every beat played counted once
        return len(np.unique(st[rows][st[rows] >= 0]))
    free = dataclasses.replace(o, variety=1, palette_size=3)
    assert states_used(dataclasses.replace(free, palette=1.0)) <= states_used(free)
    # Resumed, the palette counts the kept pieces.
    w = walker.start(low.start, dataclasses.replace(o, palette=1.0))
    w.more(20.0)
    r = walker.resume(w.plan.pieces, dataclasses.replace(o, palette=1.0))
    assert (r.state_counts == w.state_counts).all()


@pytest.mark.slow("plans many walks")
def test_walk_holds_its_key(project):
    """Held, a walk's pieces end before their key breaks and its jumps land within a step of the key
    the piece held; off, or without pitch classes, walks are as before."""
    from hz441.analysis.keys import holds, steps
    from hz441.walk import PRESETS, Walker, WalkOptions

    emb = project.load_embedding("all")
    assert emb.pitch_classes is not None
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))
    assert walker.has_keys
    places, clarity, hold = walker.keys()                 # from the space's pitch classes
    assert len(places) == len(clarity) == len(hold) == emb.n_segments and hold.min() >= 1
    assert walker.keys()[0] is places                     # computed once
    # An artificial key track: runs of 3–9 beats in four places (two pairs of neighbours a tritone
    # apart), all clear, so that holding and landing both matter.
    rng = np.random.default_rng(5)
    art = np.zeros(emb.n_segments, np.int8)
    i = 0
    while i < len(art):
        n = int(rng.integers(3, 10))
        art[i:i + n] = rng.choice([0, 1, 6, 7])
        i += n
    clear = np.ones(emb.n_segments, np.float32)
    walker._keys = (art, clear, holds(art, clear, emb.offsets, emb.silent))
    o = WalkOptions(piece=2.5, variety=1, no_repeat=1, plan_ahead=0)      # (the key, not planning, at issue)

    def walks(options):
        out = []
        for seed in range(6):
            start = int(rng.integers(0, emb.n_segments - 50))
            while emb.silent[start]:
                start += 1
            out.append(walker.walk(start, dataclasses.replace(options, seed=seed), 60.0).pieces)
        return out

    def measure(options):
        held, landed = [], []
        for ps in walks(options):
            for p in ps:
                rows = np.arange(p.row, p.row + p.beats)
                held.append(steps(art[rows], art[p.row]).max() <= 1)
            landed += [steps(art[a.row], art[b.row]) <= 1 for a, b in zip(ps, ps[1:])]
        return np.mean(held), np.mean(landed)

    held_off, landed_off = measure(o)
    held_on, landed_on = measure(dataclasses.replace(o, key=1.0))
    assert held_on == 1.0 and held_off < 1.0
    assert landed_on >= 0.9 and landed_on > landed_off
    # Off, the key track is never asked for; without pitch classes the option does nothing.
    bare = Walker(dataclasses.replace(emb, pitch_classes=None), project.tracks(), project.walk_blocks(emb))
    assert not bare.has_keys and bare.keys() is None
    start = int(np.flatnonzero(~emb.silent)[3])
    plain = bare.walk(start, o, 60.0).pieces
    keyed = bare.walk(start, dataclasses.replace(o, key=1.0), 60.0).pieces
    assert [(p.row, p.beats) for p in plain] == [(p.row, p.beats) for p in keyed]
    fresh = Walker(emb, project.tracks(), project.walk_blocks(emb))
    fresh.walk(start, o, 30.0)
    assert fresh._keys is None
    assert PRESETS["DJ"].key == 1.0 and all(p.key == 0 for n, p in PRESETS.items() if n != "DJ")


def test_walk_keeps_the_bar(project):
    """Kept, a walk's jumps land on the beat of the bar that was due; between bars of different lengths only on a
    first beat after a whole bar; beats whose bar is not known join anything; off, or without percussive measures,
    walks are as before."""
    from hz441.analysis.bars import broken, space_bars
    from hz441.walk import PRESETS, Walker, WalkOptions

    emb = project.load_embedding("all")
    n = emb.n_segments
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))
    assert walker.has_bars
    place, group, sure = walker.bars()
    assert len(place) == len(group) == len(sure) == n and (place < group).all() and walker.bars()[0] is place
    assert all(np.array_equal(a, b) for a, b in zip(space_bars(emb), (place, group, sure)))
    # The cost: nothing on the due beat, how sure both places are elsewhere.
    p, g, s = np.array([1, 2, 3, 0, 2, 0]), np.array([4, 4, 4, 3, 3, 4]), np.array([1, 0.8, 0.5, 1, 1, 0.0])
    assert broken(p, g, s, 0, np.arange(1, 6)).tolist() == [0, 0.5, 1, 1, 0]      # due: 3 of 4; the last not known
    assert broken(p, g, s, 4, np.array([5, 1, 3])).tolist() == [0, 0.8, 0]        # a whole 3: any first beat
    # Artificial bars, all sure, and half the songs in 3.
    song = np.repeat(np.arange(len(emb.track_ids)), np.diff(emb.offsets))
    beats = np.where(song % 2, 3, 4)
    walker._bars = ((np.arange(n) - emb.offsets[song]) % beats, beats, np.ones(n))
    o = WalkOptions(piece=2.0, variety=1, no_repeat=1, plan_ahead=0)
    rng = np.random.default_rng(8)
    starts = rng.choice(np.flatnonzero(~emb.silent)[:-50], 6)

    def kept(options):
        out = []
        for start in starts:
            ps = walker.walk(int(start), options, 40.0).pieces
            out += [broken(*walker._bars, a.row + a.beats - 1, np.array([b.row]))[0] == 0 for a, b in zip(ps, ps[1:])]
        return np.mean(out)

    on, off = kept(o), kept(dataclasses.replace(o, bar=0.0))
    assert o.bar == 1.0 and on >= 0.9 and on > off + 0.2
    walker._bars[2][:] = 0.0                              # nothing known: as without the option
    row = int(starts[0])
    same = [[(p.row, p.beats) for p in walker.walk(row, dataclasses.replace(o, bar=b), 40.0).pieces] for b in (0.0, 1.0)]
    assert same[0] == same[1]
    bare = Walker(dataclasses.replace(emb, percussive=None), project.tracks(), project.walk_blocks(emb))
    assert not bare.has_bars and bare.bars() is None and bare.walk(row, o, 20.0).pieces
    fresh = Walker(emb, project.tracks(), project.walk_blocks(emb))
    fresh.walk(row, dataclasses.replace(o, bar=0.0), 20.0)
    assert fresh._bars is None
    assert all(x.bar == 1.0 for x in PRESETS.values())


@pytest.mark.slow("plans many walks")
def test_walk_start_and_end(project):
    """A walk from a song's very beginning plays its lead-in; an ending is journeyed to from its time
    on and played to its song's real end, at the level it is entered at; resumed walks agree."""
    from hz441 import walk as W
    from hz441.walk import Ending, Walker, WalkOptions, song_end_rows, song_rows

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))
    o = WalkOptions(piece=1.5, variety=1, no_repeat=1)
    # The beginning: the first piece from the song's first beat, its silent intro included.
    quiet = emb.rows(ids["quiet_intro"])
    assert emb.silent[quiet.start]
    plain = walker.start(quiet.start, o)
    plain.more(10.0)
    assert plain.plan.pieces[0].row > quiet.start                 # silent beats skipped
    w = walker.start(quiet.start, o, lead_in=True)
    w.more(10.0)
    first = w.plan.pieces[0]
    assert first.row == quiet.start and first.start == 0.0
    assert first.beats == plain.plan.pieces[0].beats + (plain.plan.pieces[0].row - quiet.start)
    assert w.plan.pieces[1].row == plain.plan.pieces[1].row        # then the same walk
    # The end: free until its time, then a journey to the song's last beats, played to its end.
    low, high = emb.rows(ids["low"]), emb.rows(ids["high"])
    ending = Ending(song_end_rows(emb, ids["high"]), after=8.0)
    assert len(ending.rows) <= W.ENDING_BEATS and ending.rows[-1] == song_rows(emb, ids["high"])[-1]
    assert walker.needs_map(o, ending=ending)
    w = walker.start(low.start + 2, o, ending=ending)
    w.more(600.0)
    ps = w.plan.pieces
    assert w.ended and w.journey and w.reached == 1 and not w.missed
    last = ps[-1]
    assert last.track_id == ids["high"] and last.row + last.beats == high.stop      # to its last beat
    assert abs(last.start + last.length - (emb.times[high.stop - 1] + emb.durations[high.stop - 1])) < 1e-6
    assert last.at >= 8.0 - 1e-9                                       # not before its time
    rows = np.arange(last.row, high.stop)
    entered = rows[~emb.silent[rows]][:W.REF_BEATS]
    assert last.gain_db == pytest.approx(np.clip(w.ref_loudness - walker.loud[entered].mean(), *W.GAIN_LIMITS))
    # Ending at once: a journey from the start (as a last goal).
    now = walker.start(low.start + 2, o, ending=dataclasses.replace(ending, after=0.0))
    assert now.journey and len(now.goals) == 1
    now.more(600.0)
    assert now.ended and now.plan.pieces[-1].row + now.plan.pieces[-1].beats == high.stop
    # Waypoints first, then the ending; a waypoint reached does not end the walk before it.
    goal = song_rows(emb, ids["quiet_intro"])
    both = walker.start(low.start + 2, o, goals=[goal], ending=dataclasses.replace(ending, after=0.0))
    both.more(600.0)
    assert both.reached == 2 and both.plan.pieces[-1].track_id == ids["high"]
    # Resumed: before its time, the ending is still to come; after it, the walk ends the same way.
    r = walker.resume(ps[:1], o, ending=ending)
    assert r._ending_due == 8.0 or ps[0].at >= 8.0
    r.more(600.0)
    assert r.ended and r.plan.pieces[-1].row + r.plan.pieces[-1].beats == high.stop
    done = walker.resume(ps, o, ending=ending)
    assert done.ended and done.reached == 1


def test_song_walk(project, monkeypatch):
    """Song walks: forms typed, named and from a structure; parts walked the first time and replayed
    after (cut within the part before, landing near the part's start); flexible slots; a poor return
    brings the next part; tempo per part; intro, outro or fade-out; re-roll; recipes."""
    from hz441 import song as S
    from hz441.analysis.structure import Part, Structure
    from hz441.shadow import piece_audio
    from hz441.walk import Walker, WalkOptions, fold, song_end_rows

    # Forms.
    f = S.parse_form("A32 B24@-10% x x C16@>96 x")
    assert f.slots == ("A", "B", "x", "x", "C", "x") and f.labels == ("A", "B", "C")
    assert (f.length("A"), f.length("B"), f.length("C")) == (32, 24, 16)
    assert f.tempo("A") is None and f.tempo("B") == S.Tempo(-10.0, relative=True)
    assert f.tempo("C") == S.Tempo(96.0, gradual=True)
    assert S.parse_form(f.text) == f and f.text == "A B24@-10% x x C16@>96 x"
    assert S.parse_form("AB  xA").slots == ("A", "B", "x", "A")
    assert S.Tempo(-20, relative=True).beat(0.5) == pytest.approx(0.625) and S.Tempo(120).beat(0.4) == 0.5
    for name, text in S.NAMED_FORMS.items():
        assert S.parse_form(text).slots[0] == "A", name
    for bad in ("", "x A", "A y", "A x8", "A8 B A16", "A B A@90", "A@+10", "A@500", "A2", "A@-80%"):
        with pytest.raises(ValueError):
            S.parse_form(bad)
    st = Structure((Part("A", 0, 8), Part("B", 8, 100), Part("A", 108, 30), Part("C", 138, 40)))
    g = S.form_from_structure(st)
    assert g.slots == ("A", "B", "A", "C") and (g.length("A"), g.length("B"), g.length("C")) == (12, 64, 40)

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))
    o = WalkOptions(piece=1.5, variety=1, no_repeat=1)
    form = "A8 B8 x x C6 x"
    low = emb.rows(ids["low"])

    def parts(sw):                                     # the parts as they come, from the pieces' tags
        out = []
        for p in sw.plan.pieces:
            if not out or out[-1] != p.part:
                out.append(p.part)
        return out

    sw = S.song_walk(walker, low.start + 2, form, o)
    tags = parts(sw)
    assert [S.part_label(t) for t in tags] == sw.order and sw.order[:2] == ["A", "B"]
    assert len(sw.order) == len(S.parse_form(form).slots)
    for k, t in enumerate(tags):                       # times counted per part
        assert int(t[1:]) == sum(1 for u in tags[:k + 1] if u[0] == t[0])
    xs = sw.order[2:4] + sw.order[5:]
    assert all(not (a == b == c) for a, b, c in zip(sw.order, sw.order[1:], sw.order[2:]))
    assert set(xs) <= {"A", "B", "C"} and len(sw.returns) == len(sw.order) - 3
    ps = sw.plan.pieces
    assert all(abs(a.at + a.length - b.at) < 1e-9 for a, b in zip(ps, ps[1:]))
    for t in tags:                                     # a return replays its part's stretch
        if t.endswith("1"):
            continue
        body = sw.bodies[t[0]]
        got = [p for p in ps if p.part == t]
        mine, theirs = [(p.row, p.beats) for p in got[1:]], [(p.row, p.beats) for p in body[1:]]
        assert len(mine) <= len(theirs) and mine[:-1] == theirs[:len(mine) - 1]
        if mine:                                       # the next return may cut into its last beats
            assert mine[-1][0] == theirs[len(mine) - 1][0] and mine[-1][1] <= theirs[len(mine) - 1][1]
        assert body[0].row - S.LAND_BEFORE <= got[0].row < body[0].row + S.HEAD
        assert got[0].row + got[0].beats == body[0].row + body[0].beats
    for a, _b in zip(tags, tags[1:]):                   # the part before a return keeps some of itself
        kept = sum(p.beats for p in ps if p.part == a)
        assert kept >= min(S.KEEP_BEATS, S.parse_form(form).length(a[0]) // 2)
    for t in tags:                                     # a return lands early enough to keep as much
        kept = sum(p.beats for p in ps if p.part == t)
        assert kept >= min(S.KEEP_BEATS, sum(p.beats for p in sw.bodies[t[0]]) // 2)
    beats = sum(p.beats for p in ps)
    assert ps[-1].fade[1] == 1.0 and all(p.fade == (0.0, 0.0) for p in ps if p.at + p.length < sw.length - 8 * 1.0)
    faded = [p for p in ps if p.fade != (0.0, 0.0)]
    assert sum(p.beats for p in faded) >= S.FADE_BEATS and beats > S.FADE_BEATS
    snd = sw.part_sounds(emb)
    assert set(snd) == {"A", "B", "C"} and all(n >= 1 and 0 <= u <= 1 for n, u in snd.values())
    assert sw.worst_return == max(v for _, v in sw.returns)
    # The fade-out in the sound: a piece half way through it, its end silent.
    p0 = ps[0]
    path = project.tracks()[p0.track_id].path
    _, plain = piece_audio(p0, path, 0.0)
    _, half = piece_audio(dataclasses.replace(p0, fade=(0.5, 1.0)), path, 0.0)
    m = len(plain) // 2
    assert np.abs(half[-10:]).max() < 1e-4
    assert np.abs(half[m - 50:m + 50]).sum() == pytest.approx(0.0625 * np.abs(plain[m - 50:m + 50]).sum(), rel=0.05)
    # A poor return (every one, here): the next part comes instead, and its own slot is an x.
    monkeypatch.setattr(S, "POOR", 0.0)
    monkeypatch.setattr(S, "POOR_AFTER", 0)
    early = S.song_walk(walker, low.start + 2, "A6 B6 x C6 x", o)
    assert early.order[:3] == ["A", "B", "C"] and parts(early)[2] == "C1" and early.order[3] != "C1"
    monkeypatch.undo()
    # Tempo: a part stretched to its own (the walk made to stretch).
    tf = S.song_walk(walker, low.start + 2, "A6 B6@+20% A", o)
    assert tf.options.tempo == "stretch"
    base = float(np.median(emb.durations[low]))
    for label, body in tf.bodies.items():              # (pieces untrimmed: a trimmed one keeps its ratio)
        for p in body[:-1]:
            src = p.source_length or p.length
            want = fold((base / 1.2 if label == "B" else base) * p.beats / src)
            assert p.length / src == pytest.approx(want, rel=1.1e-3)      # (within 0.1 % it is left as it is)
    assert len(tf.bodies["B"]) > 1
    # Intro and outro: from the song's first beat; to another song's end, played to its last beat.
    quiet = emb.rows(ids["quiet_intro"])
    io = S.song_walk(walker, quiet.start + 4, "A6 B6 x", o, lead_in=True, ending=song_end_rows(emb, ids["high"]))
    first, last = io.plan.pieces[0], io.plan.pieces[-1]
    assert first.row == quiet.start and first.part in (S.INTRO, "A1")
    assert io.order[-1] == S.OUTRO and last.part == S.OUTRO and last.track_id == ids["high"]
    assert last.row + last.beats == emb.rows(ids["high"]).stop and all(p.fade == (0.0, 0.0) for p in io.plan.pieces)
    if S.INTRO in io.order:
        assert first.part == S.INTRO and io.order[0] == S.INTRO and first.beats <= S.INTRO_MAX
    # Sharing: a later part's new states cost a little before the palette's size is reached.
    pal = dataclasses.replace(o, palette=1.0, palette_size=99)
    w = walker.resume(sw.plan.pieces[:4], pal)
    cand = np.flatnonzero(~np.isin(emb.states, emb.states[S.rows_of(sw.plan.pieces[:4])]) & (emb.states >= 0))[:5]
    assert not w._palette_cost(cand).any()
    w.palette_early = S.SHARE
    assert np.all(w._palette_cost(cand) > 0) and np.all(w._palette_cost(cand) <= S.SHARE)
    # Re-roll: the part walked again, everything before it kept, the other parts' stretches kept.
    rr = S.reroll(walker, sw, "B")
    assert rr.order[:2] == ["A", "B"] and rr.rerolls == 1
    assert [(p.row, p.beats) for p in rr.bodies["A"]] == [(p.row, p.beats) for p in sw.bodies["A"]]
    assert [p.row for p in rr.bodies["B"]] != [p.row for p in sw.bodies["B"]]
    n = next(k for k, p in enumerate(sw.plan.pieces) if p.part == "B1")
    assert [(p.row, p.beats) for p in rr.plan.pieces[:n]] == [(p.row, p.beats) for p in sw.plan.pieces[:n]]
    with pytest.raises(ValueError):
        S.reroll(walker, sw, "Z")
    # Recipes keep the form, the parts, each part's stretch, the fade and the ending.
    for song in (sw, io):
        data = json.loads(json.dumps(S.to_song_recipe(song, emb, project.tracks(), "all")))
        back, missing = S.song_from_recipe(data, emb, project.tracks())
        assert not missing and back.form == song.form and back.order == song.order
        assert [(p.part, p.row, p.beats, p.fade) for p in back.plan.pieces] == \
            [(p.part, p.row, p.beats, tuple(p.fade)) for p in song.plan.pieces]
        assert {k: [p.row for p in v] for k, v in back.bodies.items()} == \
            {k: [p.row for p in v] for k, v in song.bodies.items()}
        assert back.ending_track(emb) == song.ending_track(emb)
    assert io.ending_track(emb) == ids["high"] and sw.ending_track(emb) == -1
    plain_recipe = {**S.to_song_recipe(sw, emb, project.tracks()), "song": None}
    assert S.song_from_recipe(plain_recipe, emb, project.tracks())[0] is None


@pytest.mark.slow("plans many walks")
def test_walk_timeline(project):
    """A walk's tracks: each piece's stretch of its song on the walk's clock (stretched pieces
    squeezed), novelty and speed on the walk itself, and the walk-only tracks."""
    from hz441 import song as S
    from hz441.analysis import walk_timeline as WT
    from hz441.analysis.timeline import SongContext, song_series
    from hz441.walk import Walker, WalkOptions

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))

    def context(tid):
        return SongContext(tid, emb, lambda name: emb, lambda name: None, project.store)

    o = WalkOptions(piece=1.5, variety=1, no_repeat=1, tempo="stretch", beat=0.45)
    w = walker.start(emb.rows(ids["low"]).start + 2, o)
    w.more(20.0)
    ps = w.plan.pieces
    assert any(p.source_length for p in ps)
    cache = {}
    loud = WT.walk_series("measure:loudness", ps, context, emb, cache=cache)
    assert loud.kind == "curve" and len(loud.values) == sum(p.beats for p in ps)
    assert loud.duration == pytest.approx(WT.walk_length(ps)) and np.all(np.diff(loud.times) > 0)
    rows = S.rows_of(ps)
    for p in ps:                                          # each beat at its place on the walk's clock
        k = p.length / (p.source_length or p.length)
        own = song_series("measure:loudness", context(p.track_id))
        i = np.flatnonzero((loud.times >= p.at - 1e-9) & (loud.times < p.at + p.length - 1e-9))
        assert len(i) == p.beats
        j = np.arange(p.row, p.row + p.beats) - emb.rows(p.track_id).start
        assert np.allclose(loud.values[i], own.values[j])
        assert np.allclose(loud.times[i], p.at + (own.times[j] - p.start) * k)
    states = WT.walk_series("states", ps, context, emb, cache=cache)
    assert states.kind == "strip" and np.array_equal(states.values, emb.states[rows])
    form = WT.walk_series("form", ps, context, emb, cache=cache)      # each piece's stretch of its song's form
    assert form.kind == "form" and np.array_equal(form.values, emb.parts[rows])
    img = WT.walk_series("spectrogram", ps, context, emb, cache=cache)
    assert img.kind == "image" and img.values.shape[0] == len(rows) and img.rows
    for key in ("novelty", "speed"):
        s = WT.walk_series(key, ps, context, emb, cache=cache)
        assert s.kind == "curve" and len(s.values) and np.all(np.isfinite(s.values))
    # The walk's own tracks.
    songs = WT.walk_series("walk:songs", ps, context, emb)
    assert songs.kind == "bands" and list(songs.values) == [p.track_id for p in ps]
    junction = WT.walk_series("walk:junction", ps, context, emb)
    assert junction.kind == "stems" and np.isnan(junction.values[0])
    assert np.allclose(junction.values[1:], [p.distance for p in ps[1:]]) and not junction.marks.any()
    groove = WT.walk_series("walk:groove", ps, context, emb, cache=cache)
    assert np.isnan(groove.values[0]) and np.all(np.isfinite(groove.values[1:])) and np.all(groove.values[1:] >= 0)
    palette = WT.walk_series("walk:palette", ps, context, emb, cache=cache)
    assert np.all(np.diff(palette.values) >= 0) and palette.values[-1] == len(set(emb.states[rows]) - {-1})
    tempo = WT.walk_series("walk:tempo", ps, context, emb)
    assert len(tempo.values) == 2 * len(ps)
    assert np.allclose(tempo.values[::2], [60 * p.beats / p.length for p in ps])
    gain = WT.walk_series("walk:gain", ps, context, emb)
    assert np.allclose(gain.values[::2], [p.gain_db for p in ps]) and gain.unit == "dB"
    # Where a walk time falls: its piece and the time in its song.
    p = ps[2]
    t = p.at + p.length / 2
    assert WT.piece_at(ps, t) == 2 and WT.piece_at(ps, WT.walk_length(ps) + 1) == -1
    k = p.length / (p.source_length or p.length)
    assert WT.song_time(p, t) == pytest.approx(p.start + p.length / 2 / k)
    # Per frame: each piece from an analysis of its stretch; a piece not analysed yet keeps its
    # per-beat values (curves) or is blank (images, whose per-frame rows are finer).
    from hz441.features.frames import analyse_file

    tracks = project.tracks()
    excerpts = {}
    for p in ps[:3]:
        tid, a, b = WT.span_of(p)
        excerpts[(tid, a, b)] = analyse_file(tracks[tid].path, project.cfg, 0.5, span=(a, b),
                                             song=project.store.frame_song(tid))
    frames_for = lambda p: excerpts.get(WT.span_of(p))     # noqa: E731
    fine = WT.walk_series("measure:loudness", ps, context, emb, True, {}, frames_for)
    assert fine.per_frame and np.all(np.diff(fine.times) > 0) and np.all(np.isfinite(fine.values))
    first3 = ps[2].at + ps[2].length
    n_fine = np.sum(fine.times < first3 - 1e-9)
    assert n_fine > 4 * sum(p.beats for p in ps[:3])               # frames, not beats
    assert np.sum(fine.times >= first3 - 1e-9) == sum(p.beats for p in ps[3:])   # the rest per beat
    spec = WT.walk_series("spectrogram", ps, context, emb, True, {}, frames_for)
    early, late = spec.values[spec.times < first3 - 1e-9], spec.values[spec.times >= first3 - 1e-9]
    assert np.isfinite(early).all() and np.isnan(late).all() and spec.values.shape[1] >= img.values.shape[1]
    assert WT.walk_series("states", ps, context, emb, True, {}, frames_for).values.shape == states.values.shape
    # A song walk: its parts as bands, its returns marked among the junctions.
    sw = S.song_walk(walker, emb.rows(ids["low"]).start + 2, "A6 B6 x C6 x",
                     dataclasses.replace(o, tempo="free"))
    parts = WT.walk_series("walk:parts", sw.plan.pieces, context, emb)
    assert parts.rows == [p.part for p in sw.plan.pieces] and set(parts.values) == {0, 1, 2}
    marks = WT.walk_series("walk:junction", sw.plan.pieces, context, emb).marks
    assert marks.sum() == len(sw.returns)
    assert WT.walk_series("walk:parts", ps, context, emb).values.max() == -1     # a walk has no parts


def test_seam(project):
    """A junction's seam: each block's step over its median step within songs, the nine averaged, as a
    mid-rank percentile among songs' own steps; 50 on average over those steps, 0 for no change, near
    100 for the farthest jump; the same whatever a block's scale; NaN without a beat or a reference."""
    from hz441.blocks import BLOCKS, Blocks, seam_reference

    emb = project.load_embedding("all")
    blocks = project.walk_blocks(emb)
    assert set(blocks.step) == set(BLOCKS) and all(v > 0 for v in blocks.step.values())
    audible = ~np.asarray(emb.silent, bool)
    song = np.repeat(np.arange(len(emb.track_ids)), np.diff(emb.offsets))
    t = np.flatnonzero((song[:-1] == song[1:]) & audible[:-1] & audible[1:])
    assert len(blocks.seam_steps) == len(t) and np.all(np.diff(blocks.seam_steps) >= 0)
    seams = np.array([blocks.seam(int(a), int(a) + 1) for a in t])
    assert abs(seams.mean() - 50) < 1e-6 and seams.min() >= 0 and seams.max() <= 100   # mid-ranks of themselves
    a = int(t[0])
    assert blocks.seam(a, a) == 0.0                                       # no change: smaller than any step
    far = max(np.flatnonzero(audible), key=lambda c: sum(
        np.linalg.norm(blocks.parts[b][c] - blocks.parts[b][a]) / blocks.step[b] for b in BLOCKS))
    assert blocks.seam(a, int(far)) > 95                                  # (100 when written)
    # A block's scale changes nothing: its coordinates 4 times as large, the same seams.
    parts = {b: blocks.parts[b] * (4 if b == "timbre" else 1) for b in BLOCKS}         # (the chords may be there too: no part of a seam)
    step, steps = seam_reference(parts, emb.offsets, audible)
    scaled = Blocks(parts, blocks.scale, blocks.space, step, steps)
    seams = [[b.seam(int(x), int(x) + 3) for x in t[:20]] for b in (scaled, blocks)]
    assert np.allclose(*seams, rtol=0, atol=101 / len(steps))             # one rank: two all but equal steps may change places by rounding
    assert np.isnan(blocks.seam(-1, a)) and np.isnan(Blocks(blocks.parts, blocks.scale).seam(a, a + 1))


def test_walk_blocks(project, monkeypatch):
    """Jumps judged on blocks: each block read for the space's beats, on its own scale; the blocks a
    space chooses; Present; the search on the weighted blocks joined (running sums in 32 bits,
    restarted per song); Present ranks jumps much as the space's coordinates with the percussive
    block appended did; a block's scale changes nothing, a block at weight 0 nothing either; the
    steering costs are within [0, 1]; quiet landings are avoided."""
    from hz441 import walk as W
    from hz441.blocks import BLOCKS, PERCUSSION, Blocks, as_weights, present, space_blocks
    from hz441.embedding import STANDARD_SPACES
    from hz441.analysis.keys import holds
    from hz441.matching import Corpus, groove_coords
    from hz441.walk import Walker, WalkOptions

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    blocks = project.walk_blocks(emb)
    assert project.walk_blocks(emb).parts is blocks.parts               # kept for the spaces of the same songs
    for b in BLOCKS:
        assert blocks.parts[b].shape[0] == emb.n_segments and blocks.parts[b].shape[1] <= 12
        assert blocks.parts[b].dtype == np.float32 and blocks.scale[b] > 0
    # The blocks a space chooses: its measures'; a context space's source's.
    assert space_blocks(STANDARD_SPACES["all"]) == BLOCKS == blocks.space
    assert space_blocks(STANDARD_SPACES["pitch"]) == ("pitch", "bass", "register")
    assert space_blocks(STANDARD_SPACES["harmony"]) == ("harmony",)
    real_info = project.space_info
    monkeypatch.setattr(project, "space_info",
                        lambda name, sel=1: {"measures": ["harmony", "bass"]} if name == "mine" else real_info(name, sel))
    context = dataclasses.replace(emb, measures=("context",), settings={"context": {"source": "mine"}})
    assert project.walk_blocks(context).space == ("harmony", "bass")
    monkeypatch.undo()
    # Present: the space's blocks at 1, percussion at the share it has with all nine.
    assert present(BLOCKS) == as_weights({**{b: 1.0 for b in BLOCKS}, "percussion": PERCUSSION})
    h = dict(present(("harmony",)))
    assert abs(h["percussion"] / sum(h.values()) - PERCUSSION / (PERCUSSION + 8)) < 1e-4
    assert present(("percussion",)) == (("percussion", 1.0),)
    walker = Walker(emb, project.tracks(), blocks)
    assert walker.weights(WalkOptions()) == present(BLOCKS)
    with pytest.raises(ValueError):
        as_weights({"melody": 1.0})

    # The window search's descriptors from 32-bit running sums restarted per song: as in 64 bits.
    X = blocks.parts["timbre"]
    cp = Corpus(emb, X=X)
    rows = cp.window_rows(6)
    ref = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X.astype(np.float64), axis=0)])
    offs = np.round(np.linspace(0, 6, 5)).astype(int)
    want = np.hstack([(ref[rows + b] - ref[rows + a]) / (b - a) for a, b in zip(offs[:-1], offs[1:])])
    assert np.abs(cp.descriptors(rows, 6) - want).max() < 1e-4 * np.abs(want).max()

    # Present against the space's coordinates with the percussive block at a quarter of their variance
    # (the walks before blocks): every audible beat of the other songs, from cuts in every song.
    old = groove_coords(emb, 0.25)
    o = W.PRESETS["Drift"]
    rng = np.random.default_rng(4)
    audible = ~emb.silent
    rhos = []
    for t in emb.track_ids:
        sl = emb.rows(int(t))
        for q in rng.choice(np.arange(sl.start + 4, sl.stop - 3), 6, replace=False):
            if not audible[q - 3:q + 3].all():
                continue
            c = np.flatnonzero(audible & (cp.song != cp.song[q]))
            c = c[c + 2 <= cp.end[c]]
            hist = list(range(q - 3, q + 1))
            new = walker._score(int(q), hist, c, o, 2)
            was = W._functional(old, cp.start, int(q), hist, c, 4, 2)
            rhos.append(np.corrcoef(np.argsort(np.argsort(new)), np.argsort(np.argsort(was)))[0, 1])
    assert len(rhos) > 10 and np.median(rhos) > 0.9          # (0.99 when written)

    # A block's scale changes nothing: its coordinates and its scale 4 times as large, the same walk.
    low = emb.rows(ids["low"])
    o = WalkOptions(piece=1.5, variety=3, seed=2, no_repeat=1, plan_ahead=0)   # (the score at issue)
    base = [(p.row, p.beats) for p in walker.walk(low.start, o, 30.0).pieces]
    scaled = Blocks({**blocks.parts, "timbre": blocks.parts["timbre"] * 4},
                    {**blocks.scale, "timbre": blocks.scale["timbre"] * 4}, blocks.space)
    assert [(p.row, p.beats) for p in Walker(emb, project.tracks(), scaled).walk(low.start, o, 30.0).pieces] == base
    # A block at weight 0 is not used: noise in it changes nothing, and it is not searched.
    w0 = dataclasses.replace(o, weights=(("harmony", 1.0), ("timbre", 2.0), ("spectrum", 0.0)))
    assert walker.weights(w0) == (("harmony", 1.0), ("timbre", 2.0))
    assert walker.judge(w0).search.X.shape[1] == blocks.parts["harmony"].shape[1] + blocks.parts["timbre"].shape[1]
    noisy = Blocks({**blocks.parts, "spectrum": rng.standard_normal(blocks.parts["spectrum"].shape).astype(np.float32)},
                   blocks.scale, blocks.space)
    a = [(p.row, p.beats) for p in walker.walk(low.start, w0, 30.0).pieces]
    assert [(p.row, p.beats) for p in Walker(emb, project.tracks(), noisy).walk(low.start, w0, 30.0).pieces] == a
    assert a != base                                    # (other weights, another walk)
    assert len(walker._judges) <= W.KEEP_JUDGES

    # The steering costs are within [0, 1]: the key's (an artificial key track: far, clear, short) and
    # the quiet landings'.
    places = rng.choice([0, 1, 6, 7], emb.n_segments).astype(np.int8)
    clear = np.ones(emb.n_segments, np.float32)
    keys = (places, clear, holds(places, clear, emb.offsets, emb.silent))
    w = walker.start(low.start, dataclasses.replace(o, key=1.0, piece=8.0))
    c = np.flatnonzero(audible)
    cost = w._key_cost(low.start, c, keys)
    assert cost.min() >= 0.0 and cost.max() <= 1.0 and cost.max() > 0.5
    quiet = w._quiet_cost(c)
    assert quiet.min() >= 0.0 and quiet.max() <= 1.0

    # Quiet landings: "high" made 40 dB quieter, walks from "low" land in it less often with the cost.
    loud = walker.loud.copy()
    walker.loud = loud.copy()
    high = emb.rows(ids["high"])
    walker.loud[high.start:high.stop] -= 40.0
    assert w._quiet_cost(np.array([high.start + 4]))[0] == 1.0

    def landed(strength):
        n = 0
        for seed in range(4):
            ps = walker.walk(low.start, dataclasses.replace(o, seed=seed, quiet=strength), 40.0).pieces
            n += sum(p.track_id == ids["high"] for p in ps[1:])
        return n
    off, on = landed(0.0), landed(1.0)
    walker.loud = loud
    assert on < off and on <= 1


@pytest.mark.slow("plans many walks")
def test_walk_plan_ahead(project):
    """Planning ahead: on the same starts, routes of two or three pieces join no worse on average than
    the best next jump alone; the walk's own state is untouched by the copies it plans on; the same
    seed walks the same way, planned at once or in stretches."""
    from hz441.walk import Walker, WalkOptions

    emb = project.load_embedding("all")
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))
    audible = np.flatnonzero(~emb.silent)
    starts = audible[np.linspace(0, len(audible) - 40, 6).astype(int)]
    o = WalkOptions(piece=1.5, variety=1, no_repeat=1)

    def mean_junction(plan_ahead):
        js = []
        for r in starts:
            ps = walker.walk(int(r), dataclasses.replace(o, plan_ahead=plan_ahead), 30.0).pieces
            js += [p.distance for p in ps[1:] if np.isfinite(p.distance)]
        return np.mean(js)
    greedy, two, three = mean_junction(0), mean_junction(2), mean_junction(3)
    assert two <= greedy and three < greedy             # (0.325, 0.318, 0.287 when written)

    # The copies leave the walk as it was: one step played, the beats played are its pieces' only.
    w = walker.start(int(starts[0]), dataclasses.replace(o, plan_ahead=3, variety=3, seed=4))
    w.more(20.0)
    rows = [r for p in w.plan.pieces for r in range(p.row, p.row + p.beats)]
    assert len(rows) == len(set(rows)) and w.played.sum() == len(rows)
    assert abs(w.time - sum(p.length for p in w.plan.pieces)) < 1e-6
    # The same seed, the same walk; planned at once or in stretches.
    once = walker.walk(int(starts[0]), dataclasses.replace(o, plan_ahead=3, variety=3, seed=4), 20.0).pieces
    assert [(p.row, p.beats) for p in once] == [(p.row, p.beats) for p in w.plan.pieces][:len(once)]
    s = walker.start(int(starts[0]), dataclasses.replace(o, plan_ahead=3, variety=3, seed=4))
    for _ in range(4):
        s.more(5.0)
    n = min(len(once), len(s.plan.pieces))
    assert n > 3 and [(p.row, p.beats) for p in s.plan.pieces[:n]] == [(p.row, p.beats) for p in once[:n]]


def test_walks_by_chords(project, tmp_path, monkeypatch, request):
    """The chords as something to judge jumps on: off unless weighted; two beats sure of a chord at 0 or at the farthest, one
    without chords that far from all; landings on the chord that was due; read again when songs are separated."""
    from hz441.blocks import (BLOCKS, CHORDS, CHORD_WEIGHT, PRESENT, PRESENT_CHORDS, SCORES, SPACE, Blocks, chord_coordinates,
                              score_weights)
    from hz441.walk import Walker, WalkOptions

    emb = project.load_embedding("all")
    # The scores: only one has them, with the same share in every space.
    for space in (BLOCKS, ("harmony",)):
        w = dict(score_weights(PRESENT_CHORDS, space))
        assert w.pop(CHORDS) == pytest.approx(CHORD_WEIGHT * sum(w.values()), abs=1e-3) and w == dict(score_weights(PRESENT, space))
        assert all(CHORDS not in dict(score_weights(name, space)) for name in (PRESENT, SPACE, *SCORES))
    assert dict(score_weights(PRESENT_CHORDS, BLOCKS))[CHORDS] == 3

    # The coordinates. Every song goes round four chords; the last one has none.
    chances, chord = {}, np.full(emb.n_segments, -1)
    for i, tid in enumerate(emb.track_ids[:-1]):
        rows = emb.rows(int(tid))
        chord[rows] = np.random.default_rng(i).integers(0, 4, rows.stop - rows.start)
        chances[int(tid)] = np.eye(25)[chord[rows]]
    x, scale = chord_coordinates(emb, chances)
    a = emb.rows(int(emb.track_ids[0])).start
    d = np.linalg.norm(x - x[a], axis=1)
    known = chord >= 0
    assert scale == pytest.approx(2 ** 0.5) and np.allclose(d[known], np.where(chord[known] == chord[a], 0, 2 ** 0.5))
    assert np.allclose(d[~known], 2 ** 0.5)
    lone = np.flatnonzero(~known)[:40]
    between = np.linalg.norm(x[lone][:, None] - x[lone][None], axis=2)[np.triu_indices(len(lone), 1)]
    assert abs(between.mean() - 2 ** 0.5) < 0.05 and between.min() > 0.8
    assert chord_coordinates(emb, {})[0].shape == (emb.n_segments, 1) and not chord_coordinates(emb, {})[0].any()

    # Landings: on the chord due, where the song's own next beat had it.
    monkeypatch.setattr(project, "parts", type(project.parts)(tmp_path))
    request.addfinalizer(project.forget_chords)                             # (the library is that of all the tests)
    blocks = project.walk_blocks(emb)
    assert CHORDS not in blocks.parts                                       # not read until weighted
    walker = Walker(emb, project.tracks(), Blocks(blocks.parts, dict(blocks.scale), blocks.space, read_chords=lambda: (x, scale)))
    ok, played = np.ones(len(emb.track_ids), bool), np.zeros(emb.n_segments, bool)
    q = a + 20
    o = WalkOptions(look_back=0, look_ahead=1, weights=((CHORDS, 1.0),))
    (c, score), = walker.jumps([(q, list(range(a, q + 1)))], o, ok, played)
    assert (chord[c] == chord[q + 1]).sum() > 20 and np.allclose(score, np.where(chord[c] == chord[q + 1], 0, 1), atol=1e-6)
    walker.blocks.parts.pop(CHORDS)

    # From the project: none known, nothing changes; once a song's parts are read, its chords are.
    w = Walker(emb, project.tracks(), project.walk_blocks(emb))
    both = [w.jumps([(q, list(range(a, q + 1)))], WalkOptions(weights=score_weights(name, BLOCKS)), ok, played)[0]
            for name in (PRESENT, PRESENT_CHORDS)]
    assert np.argmin(both[0][1]) == np.argmin(both[1][1]) and not w.blocks.parts[CHORDS].any()
    tid = int(emb.track_ids[0])
    n = emb.rows(tid).stop - emb.rows(tid).start
    from test_parts import made_up_notes
    due, made = made_up_notes(n)
    (project.parts.sound(tid, "voice").parent).mkdir(parents=True)
    project.parts.save_notes(tid, project.cfg.key, made)
    assert not project.walk_blocks(emb).judged_on(CHORDS)[0].any()          # kept …
    project.forget_chords()                                                 # … until told
    y, _ = project.walk_blocks(emb).judged_on(CHORDS)
    rows = emb.rows(tid)
    assert (y[rows, :25].argmax(1) == due).mean() > 0.9 and not y[rows.stop:, :25].any() and y[rows.stop:, 25:].any()
    assert project.walk_blocks(emb).parts["timbre"] is blocks.parts["timbre"]

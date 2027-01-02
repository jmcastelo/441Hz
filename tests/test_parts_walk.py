"""Walks that mix the parts of songs (`hz441.parts_walk`), over made-up songs whose chords, bars and levels are known."""

import dataclasses

import numpy as np
import pytest

from hz441.analysis.parts import FLOOR
from hz441.lanes import Added
from hz441.parts import PARTS
from hz441.parts_walk import BAR, Material, PartsWalk, Unfit, copied, describe, turned
from hz441.walk import WalkOptions

from helpers import write_sound

SONGS, BEATS = 40, 160
PATCH = WalkOptions(mix="patchwork", piece=4.0, no_repeat=6)
HAND = dataclasses.replace(PATCH, mix="handover")
STEADY, STEADY_HAND = (dataclasses.replace(o, mix_steady=True) for o in (PATCH, HAND))      # (the others follow the harmony's beats)


def material(seed=0, **changes):
    """Songs of 160 beats, a chord a bar on four chords in a key of its own; some slower, some without a voice or drums."""
    rng = np.random.default_rng(seed)
    n = SONGS * BEATS
    offsets = np.arange(SONGS + 1) * BEATS
    beat = np.repeat(0.5 * 2 ** rng.uniform(-0.25, 0.25, SONGS), BEATS) * rng.normal(1, 0.01, n)
    times = np.concatenate([np.cumsum(beat[a:a + BEATS]) - beat[a] for a in offsets[:-1]])
    key = rng.integers(0, 12, SONGS)
    turn = np.array([0, 5, 21, 7])                              # I IV vi V
    chord = np.concatenate([(turn[np.arange(BEATS) // BAR % 4] % 12 + k) % 12 + turn[np.arange(BEATS) // BAR % 4] // 12 * 12
                            for k in key])
    chances = np.full((n, 25), 0.2 / 24, np.float32)
    chances[np.arange(n), chord] = 0.8
    level = {part: np.full(n, -10.0, np.float32) for part in PARTS}
    song = np.repeat(np.arange(SONGS), BEATS)
    level["voice"][song % 5 == 1] = FLOOR
    level["drums"][song % 5 == 2] = FLOOR
    given = dict(offsets=offsets, track_ids=np.arange(100, 100 + SONGS), times=times, durations=beat, audible=np.ones(n, bool),
                 chances=chances, place=np.arange(n) % BAR, group=np.full(n, BAR), sure=np.ones(n), level=level,
                 edge={"voice": np.where(np.arange(n) % 8 == 0, FLOOR, -15.0).astype(np.float32)}, groove=rng.normal(0, 0.3, (n, 3)),
                 loud=rng.uniform(-25, -15, SONGS), tuning=rng.uniform(-0.3, 0.3, SONGS), ready=np.ones(SONGS, bool))
    return Material(**(given | changes))


@pytest.fixture(scope="module")
def songs():
    return material()


def check(m, w, gaps=False):
    """What holds in every walk: each lane without overlaps (nor gaps), its pieces on the walk's beats, limits kept."""
    o, plan = w.options, w.plan
    for part, lane in plan.lanes.items():
        k = 0                                                    # the walk's beats so far
        for p in lane.pieces:
            if gaps and p.on > k:                                # nobody could play: whole bars of rest
                assert (p.on - k) % BAR == 0
                k = p.on
            assert p.lane == part and p.on == k and p.beats > 0
            assert (p.at, p.at + p.length) == pytest.approx((plan.when(k), plan.when(k + p.beats)))
            assert len(p.laid) == (0 if plan.grid is None else p.beats + 1) and list(p.laid) == sorted(set(p.laid))
            assert len(p.marks) == p.beats + 1 and (np.diff(p.marks) > 0).all() and p.marks[0] == m.times[p.row] == p.start
            assert m.song[p.row] == m.song[p.row + p.beats - 1] and m.track_ids[m.song[p.row]] == p.track_id
            assert abs(p.up) <= o.mix_keys and (part != "drums" or p.bend == 0)
            if p.track_id != w.plan.track_id:
                assert abs(np.log2(p.source_length / p.length)) <= np.log2(1 + o.mix_stretch) + 0.02
                assert part == "drums" or p.bend == pytest.approx(
                    p.up + m.tuning[m.song[w.row]] - m.tuning[m.song[p.row]])
            k += p.beats
    return w.plan.pieces


def test_how_much_lies_in_each_key(songs):
    """Of passages of any length: what `in_key` says of each key."""
    a, b = np.array([3, 200, 500]), np.array([35, 204, 500])
    got = songs.keys(a, b)
    assert got.shape == (3, 12) and np.allclose(got[:2], [[songs.in_key(a[k:k + 1], b[k] - a[k], key)[0] for key in range(12)] for k in (0, 1)], atol=1e-5)
    assert (got[2] == 0).all()                                  # (none at all)


@pytest.mark.parametrize("piece", [4.0, 1.0])
@pytest.mark.parametrize("options", [PATCH, HAND, STEADY, STEADY_HAND])
def test_every_lane_plays_on(songs, options, piece):
    w = PartsWalk(songs, 2 * BEATS + 2, dataclasses.replace(options, seed=3, piece=piece))      # (song 2: no drums)
    w.more(60)
    check(songs, w)
    assert w.time >= 60 and not w.ended and w.row == 2 * BEATS + 4                   # from a bar's first beat
    assert len(w.plan.songs()) > 5
    assert set(w.plan.sounding(30.0)) == set(PARTS)
    assert describe(w.plan, str).count("\n") == len(w.plan.pieces)


def test_a_steady_tempo_is_the_starting_songs_unless_set(songs):
    """And that of the ordinary stretched walks (`beat`) is none of its business."""
    own = PartsWalk(songs, 0, STEADY).plan.beat
    first = songs.offsets[0]
    assert own == pytest.approx(np.median(songs.durations[first:first + 32]), rel=0.02)
    assert PartsWalk(songs, 0, dataclasses.replace(STEADY, tempo="stretch", beat=0.3)).plan.beat == own
    w = PartsWalk(songs, 0, dataclasses.replace(STEADY, mix_beat=0.4))
    w.more(20)
    assert w.plan.grid is None and [p.length / p.beats for p in w.plan.pieces] == pytest.approx([0.4] * len(w.plan.pieces))


# What each kind of walk that mixes parts goes by; the panel hides the rest.
USED = {"mix", "piece", "variety", "seed", "no_repeat", "mix_keys", "mix_stretch", "mix_steady", "mix_beat", "mix_alike", "mix_fade", "mix_beats"}
WHO = {"mix_harmony", "mix_tune", "mix_drums", "mix_finish", "mix_few", "mix_fit", "mix_more"}


@pytest.mark.parametrize("options, used", [(PATCH, USED | WHO), (HAND, USED)])
def test_an_option_it_does_not_use_does_not_act(songs, options, used):
    """Whatever it is: what was chosen for a walk of whole songs, and is hidden now, must not come in."""
    unlike = dict(mix_harmony="piano", mix_tune="trumpet", mix_drums="percussion", tempo="stretch", weights=(("harmony", 1.0),),
                  mix_more=(Added("fifth", ("voice",)),))
    others = {f.name: unlike.get(f.name) or (not f.default if isinstance(f.default, bool) else f.default + 1)
              for f in dataclasses.fields(WalkOptions) if f.name not in used}
    assert len(others) > 12
    plans = [PartsWalk(songs, 0, o) for o in (options, dataclasses.replace(options, **others))]
    for w in plans:
        w.more(40)
    plain, same = (repr((w.plan.pieces, w.plan.beat)) for w in plans)
    assert plain == same


def test_a_seed_counts_only_with_variety(songs):
    def rows(**options):
        w = PartsWalk(songs, 0, dataclasses.replace(PATCH, **options))
        w.more(40)
        return [p.row for p in w.plan.pieces]
    assert rows(variety=1, seed=1) == rows(variety=1, seed=2) and rows(variety=5, seed=1) != rows(variety=5, seed=2)


def test_grown_in_steps_and_seeds(songs):
    for o in (PATCH, HAND):
        def rows(w):
            return [(p.lane, p.row, p.up) for p in w.plan.pieces if p.at < 40]
        once, steps, other = (PartsWalk(songs, 0, dataclasses.replace(o, seed=s)) for s in (1, 1, 2))
        once.more(50)
        for _ in range(10):
            new = steps.more(5, extend=False)
            steps.plan.extend(new)
        other.more(50)
        assert rows(once) == rows(steps) != rows(other)
        assert not PartsWalk(songs, 0, o).more(50, cancelled=lambda: True)


@pytest.mark.parametrize("fit", [False, True])
def test_patchwork_agrees(songs, fit):
    """The chosen pieces have the chords of the rest, moved in key; without moving, fewer; songs do not come back soon."""
    def agreement(options):
        w = PartsWalk(songs, 0, options)
        w.more(90)
        check(songs, w)
        same = []
        lead = np.concatenate([turned(songs.chances[p.row:p.row + p.beats], p.up) for p in w.plan.lanes["rest"].pieces])
        for part in ("bass", "voice"):
            at = 0
            for p in w.plan.lanes[part].pieces:
                due = lead[at:at + p.beats].argmax(1)
                got = turned(songs.chances[p.row:p.row + p.beats], p.up).argmax(1)[:len(due)]
                same += (due == got).tolist() if at else []
                at += p.beats
        return w, np.mean(same)

    w, moved = agreement(dataclasses.replace(PATCH, mix_fit=fit, mix_keys=6, mix_stretch=0.4, variety=1))
    _, still = agreement(dataclasses.replace(PATCH, mix_fit=fit, mix_keys=0, mix_stretch=0.05))
    assert moved > 0.95 and still < moved
    order = [p.track_id for p in w.plan.pieces if p.at > 0]
    assert all(a != b for a, b in zip(order, order[1:]))
    # A part only from songs that have it; the voice from where it is quiet.
    for p in w.plan.pieces:
        if p.at > 0:
            assert not (p.lane == "drums" and songs.song[p.row] % 5 == 2)
            assert not (p.lane == "voice" and songs.song[p.row] % 5 == 1)
    voices = [p for p in w.plan.lanes["voice"].pieces if p.at > 0]
    assert fit or np.mean([songs.edge["voice"][p.row] == FLOOR for p in voices]) > 0.8       # (as all lengths fit here, the longest is cheaper)
    # Each part as loud as it is in the starting song.
    for p in w.plan.lanes["bass"].pieces[1:]:
        want = songs.loud[songs.song[0]] - songs.loud[songs.song[p.row]]
        assert p.gain_db == pytest.approx(min(want, 10), abs=0.01)


def apart_in_loudness():
    """Songs of which the first is in the middle, half of the others 25 dB louder and half 25 dB softer."""
    loud = np.where(np.arange(SONGS) % 2, 5.0, -45.0)
    loud[0] = -20.0
    return loud


@pytest.mark.parametrize("options, most", [(PATCH, 10.0), (HAND, 14.0)])
def test_loud_music_is_lowered_as_far_as_it_takes_and_soft_music_raised_a_little(options, most):
    """To raise it brings up what the separation left of the others; to lower it does no harm."""
    m = material(loud=apart_in_loudness())
    w = PartsWalk(m, 0, options)
    w.more(90)
    gains = {lane: {round(p.gain_db, 3) for p in plan.pieces if p.track_id != 100} for lane, plan in w.plan.lanes.items()}
    assert gains == dict.fromkeys(PARTS, {-25.0, most})
    assert {p.gain_db for p in w.plan.pieces if p.track_id == 100} == {0.0}


@pytest.mark.parametrize("own, heard", [(-28.0, -20.0), (-19.0, -19.0), (-4.0, -4.0), (FLOOR, -10.0)])
def test_a_part_the_starting_song_hardly_has_does_not_silence_the_others(own, heard):
    """As loud as there, but no more than 10 dB under what is usual (−10 dB here); where it does not play, the usual."""
    m = material(loud=np.full(SONGS, -20.0))
    m.level["drums"][:BEATS] = own
    w = PartsWalk(m, 0, PATCH)
    w.more(60)
    later = [p for p in w.plan.lanes["drums"].pieces if p.at > 0]
    assert len(later) > 3 and [m.part_db(p.row, p.beats, "drums") + p.gain_db for p in later] == pytest.approx([heard - 20.0] * len(later))
    assert w.plan.lanes["drums"].pieces[0].gain_db == 0.0                            # the starting song itself, as recorded


def test_what_is_usual_for_a_part_counts_only_where_it_is_heard():
    """Most songs have no drums here, and in some beats nothing is heard at all: neither makes drums usually faint."""
    m = material(audible=np.arange(SONGS * BEATS) % BEATS >= 8)
    m.level["drums"][10 * BEATS:] = FLOOR
    m.level["bass"][~m.audible] = -29.0
    m.level["bass"][:BEATS] = -29.0
    assert m.usual_db == pytest.approx(dict.fromkeys(PARTS, -10.0))
    m.level["voice"][:] = FLOOR
    assert material(level=m.level).usual_db["voice"] == 0.0                     # nobody sings: nothing to be brought to


def test_handover_one_song_after_another(songs):
    w = PartsWalk(songs, 0, HAND)
    w.more(60)
    order = {part: [p.track_id for p in lane.pieces] for part, lane in w.plan.lanes.items()}
    n = min(map(len, order.values()))
    assert n > 3 and all(order[part][:n] == order["drums"][:n] for part in PARTS)
    for i in range(1, n):
        a, b, c, v = (w.plan.lanes[part].pieces[i] for part in PARTS)
        assert a.at < b.at < c.at <= v.at                       # drums, bass, rest, then the voice
        assert len({p.gain_db for p in (a, b, c, v)}) == 1 and len({p.up for p in (b, c, v)}) == 1
        assert b.row - a.row == b.on - a.on                    # one song, in time with itself


def _changes(w):
    """The four pieces that enter with each new song of a handover: {part: piece}, and the voice's that ends."""
    lanes = {part: lane.pieces for part, lane in w.plan.lanes.items()}
    for i in range(1, min(map(len, lanes.values()))):
        yield {part: pieces[i] for part, pieces in lanes.items()}, lanes["voice"][i - 1]


@pytest.mark.parametrize("piece", [4.0, 8.0])
def test_the_parts_of_a_handover_enter_one_after_another(piece):
    """The bass a quarter and the rest half of the change after the drums; the voice where both songs are quiet, in the second half or up
    to a bar later."""
    quiet = np.random.default_rng(1).random(SONGS * BEATS) < 0.4
    w = PartsWalk(material(edge={"voice": np.where(quiet, FLOOR, -15.0).astype(np.float32)}), 0, dataclasses.replace(HAND, piece=piece))
    w.more(120)
    n, met = w.change, 0
    for new, old in _changes(w):
        on = {part: p.on - new["drums"].on for part, p in new.items()}
        assert (on["bass"], on["rest"]) == (n // 4, n // 2) and n // 2 <= on["voice"] <= n + min(BAR, n // 4)
        k = np.arange(n // 2, n + min(BAR, n // 4) + 1)
        both = quiet[new["drums"].row + k] & quiet[old.row + new["drums"].on - old.on + k]
        if both.any():
            met += 1
            assert both[on["voice"] - n // 2]
            nearest = k[both][np.argmin(np.abs(k[both] - 0.85 * n))]        # of several, the one nearest to the end of the change
            assert on["voice"] == nearest
    assert met > 3


def _silent_after(beats):
    return material(audible=np.arange(SONGS * BEATS) % BEATS < beats)


@pytest.mark.parametrize("pool", [None, [100]])
def test_a_handover_plays_no_silence(pool):
    """Each song falls silent after 60 of its beats: whoever is next is there before, or the walk ends."""
    m = _silent_after(60)
    w = PartsWalk(m, 0, dataclasses.replace(HAND, no_repeat=2), pool=pool)
    w.more(60)
    check(m, w)
    assert all(m.audible[p.row:p.row + p.beats].all() for p in w.plan.pieces)
    assert w.ended == (pool is not None)


def test_the_last_song_of_a_handover_plays_to_its_silence():
    """Or to its end, or as long as a song may play: two pieces and a change."""
    for silent, piece, wanted in ((50, 40.0, 50), (BEATS, 40.0, BEATS), (BEATS, 4.0, None)):
        w = PartsWalk(_silent_after(silent), 0, dataclasses.replace(HAND, piece=piece), pool=[100])
        w.more(300)
        assert w.ended and {lane.pieces[-1].on + lane.pieces[-1].beats for lane in w.plan.lanes.values()} == {wanted or 2 * w.unit + w.change}


def test_dull_harmony_costs():
    """Songs that stay on one chord agree with anything; the rest prefers those that move."""
    m = material()
    still = np.arange(SONGS) % 2 == 1
    rows = still[m.song]
    chances = m.chances.copy()
    chances[rows] = 0.2 / 24
    chances[np.flatnonzero(rows), 0] = 0.8
    m = material(chances=chances)
    assert 1.8 < m.usual < 2.3                                  # half of the songs change every four beats
    assert m.dull(np.array([0, BEATS]), 32) == pytest.approx([0, 1]) and m.dull(np.array([0]), 4) == 1
    assert material(chances=np.tile(chances[BEATS], (len(chances), 1))).usual == 1     # nothing moves: no division by nothing
    w = PartsWalk(m, 0, dataclasses.replace(PATCH, mix_keys=6, mix_stretch=0.4, variety=1))
    w.more(60)
    lead = [p for p in w.plan.lanes["rest"].pieces if p.at > 0]
    assert np.mean([still[m.song[p.row]] for p in lead]) < 0.5


def test_where_it_cannot_start_or_go_on():
    m = material(ready=np.arange(SONGS) != 1, sure=np.repeat(np.arange(SONGS) != 3, BEATS).astype(float))
    with pytest.raises(Unfit, match="separated"):
        PartsWalk(m, BEATS + 5, PATCH)
    with pytest.raises(Unfit, match="bars"):
        PartsWalk(m, 3 * BEATS, PATCH)
    with pytest.raises(ValueError, match="form"):
        PartsWalk(m, 0, WalkOptions())
    assert m.songs().sum() == SONGS - 2 and m.songs([100, 101, 104]).sum() == 2
    for o in (PATCH, HAND):
        w = PartsWalk(m, 0, o, pool=[100, 101, 104])            # two songs only
        w.more(300)
        check(m, w, gaps=True)
        assert w.plan.songs() <= {100, 104}
        alone = PartsWalk(m, 0, o, pool=[100])                  # nowhere to go: the song itself, then the end
        alone.more(300)
        check(m, alone)
        assert alone.ended and alone.plan.songs() == {100} and alone.time > 5
        late = PartsWalk(m, BEATS - 2, o)                       # from a song's last beats
        late.more(20)
        assert late.time >= 20 and late.row == BEATS - (BAR if o is PATCH else 4 * BAR)


def test_material_of_a_project(project, tmp_path, monkeypatch):
    """Read from the space, the parts' notes and their levels; songs without parts are left out."""
    from test_parts import made_up_notes

    monkeypatch.setattr(project, "parts", type(project.parts)(tmp_path))
    emb = project.load_embedding("all")
    tid = int(emb.track_ids[1])
    rows = emb.rows(tid)
    chord, notes = made_up_notes(rows.stop - rows.start)
    folder = project.parts.path(tid)
    folder.mkdir(parents=True)
    project.parts.save_notes(tid, project.cfg.key, notes)
    steps = int(np.ceil(10 * (emb.times[rows][-1] + 1)))
    levels = np.full((5, steps), 0.01, np.float32)
    levels[3, :steps // 2] = 0                                  # the voice comes in half-way
    np.save(folder / "levels.npy", levels)
    (folder / "info.json").write_text("{}")
    m = project.parts_material(emb, project.tracks())
    assert m.ready.tolist() == [int(t) == tid for t in emb.track_ids]
    assert (m.chord[rows] == chord).mean() > 0.9 and not m.chances[:rows.start].any()
    assert (m.notes["bass"][rows].argmax(1) == chord % 12).all() and not any(v[:rows.start].any() for v in m.notes.values())
    voice = m.level["voice"][rows]
    assert voice[0] == FLOOR and voice[-2] == pytest.approx(0, abs=0.1) and m.loud[1] == pytest.approx(-20, abs=0.01)
    assert np.isfinite(m.tuning).all() and m.edge["voice"][rows][0] == FLOOR and len(m.groove) == emb.n_segments
    assert m.ends[rows.stop - 1] == pytest.approx(emb.times[rows.stop - 1] + emb.durations[rows.stop - 1])


# --- sound ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sounding(tmp_path_factory):
    """The songs as sound: each part a tone on the song's chords' root (the drums clicks), and where its files are."""
    from hz441.audition import SR

    m = material()
    folder = tmp_path_factory.mktemp("parts")

    def sound(tid, part):
        path = folder / f"{tid}-{part}.wav"
        if not path.exists():
            i = int(tid) - 100
            rows = slice(i * BEATS, (i + 1) * BEATS)
            marks = np.append(m.times[rows], m.ends[rows][-1])
            n = int(marks[-1] * SR)
            if part == "drums":
                x, click = np.zeros(n + 2000), 0.5 * np.random.default_rng(i).standard_normal(400) * np.exp(-np.arange(400) / 80)
                for t in marks[:-1]:
                    x[int(t * SR):int(t * SR) + 400] += click
                x = x[:n]
            else:
                x = 0.1 * np.sin(2 * np.pi * {"bass": 110, "rest": 440, "voice": 660}[part] * 2 ** (m.tuning[i] / 12) * np.arange(n) / SR)
            write_sound(path, np.stack([x, x], 1))
        return path
    return m, sound


@pytest.mark.slow("renders whole walks")
@pytest.mark.parametrize("steady", [False, True])
def test_on_the_beat_and_in_tune(sounding, steady):
    """The rendered lanes: every click on the walk's beat, every tone moved by its piece's semitones, tunings made alike."""
    from hz441.audition import SR
    from hz441.parts_sound import render_parts

    m, sound = sounding
    w = PartsWalk(m, 0, dataclasses.replace(PATCH, seed=2, mix_steady=steady), seconds=30)
    w.more(100)
    check(m, w)
    plan, d = w.plan, w.plan.beat
    assert w.ended and abs(plan.length - 30) < BAR * d
    assert all(lane.pieces[-1].at + lane.pieces[-1].length == pytest.approx(plan.length) for lane in plan.lanes.values())
    drums = render_parts(plan, sound, parts=["drums"])
    assert len(drums) == int(plan.length * SR)
    for k in range(1, plan.beat_at(plan.length) - 8):
        i = int((plan.when(k) - 0.05) * SR)
        near = np.abs(drums[i:i + int(0.1 * SR), 0])
        if near.max() > 0.02:                                                       # (the songs without drums)
            assert abs(np.flatnonzero(near > near.max() / 4)[0] / SR - 0.05) < 0.004
    rest = render_parts(plan, sound, parts=["rest"])[:, 0]
    for p in plan.lanes["rest"].pieces[:-1]:
        a = int((p.at + 0.2) * SR)
        x = rest[a:a + int((p.length - 0.4) * SR)]
        got = np.argmax(np.abs(np.fft.rfft(x * np.hanning(len(x)), 8 * len(x)))) * SR / (8 * len(x))
        want = 440 * 2 ** ((p.up + m.tuning[m.song[w.row]]) / 12)
        assert abs(1200 * np.log2(got / want)) < 6
    # Its last two bars fade to nothing.
    level = [np.abs(rest[int(t * SR):int((t + d) * SR)]).max() for t in plan.length - d * np.array([9, 4, 1])]
    assert level[0] > level[1] > level[2] and np.abs(rest[-100:]).max() < 1e-3
    for seconds in (7, 30):                                                         # a handover too
        h = PartsWalk(m, 0, dataclasses.replace(HAND, mix_steady=steady), seconds=seconds)
        h.more(100)
        check(m, h)
        assert h.ended and {x.pieces[-1].on + x.pieces[-1].beats for x in h.plan.lanes.values()} == {h.limit} and h.limit % BAR == 0
        assert abs(h.plan.length - seconds) < BAR * d


@pytest.mark.slow("renders whole walks")
def test_played_live_as_rendered(sounding):
    from hz441.audition import SR
    from hz441.parts_sound import PartsStream, render_parts

    m, sound = sounding
    w = PartsWalk(m, 0, dataclasses.replace(PATCH, piece=2.0))
    w.more(15)
    whole = render_parts(w.plan, sound, (6.0, 10.0))
    stream = PartsStream()
    try:
        stream.set_plan(w.plan, sound, m.track_ids[:3])
        stream.seek(6.0)
        assert not stream.render(441).any()                                         # nothing decoded yet
        stream.seek(6.0)
        stream.prefetch(wait=True)
        live = np.concatenate([stream.render(441) for _ in range(400)])
        assert np.abs(live[SR // 100:] - whole[SR // 100:]).max() < 1e-3 and np.abs(live).max() > 0.1
        assert stream.position == pytest.approx(10.0)
        assert stream.piece_at(7.0).lane == "rest" and stream.piece_at(1e4) is None
        w.plan.extend(w.more(20, extend=False))                                     # it grows, and goes on
        stream.seek(24.0)
        stream.prefetch(wait=True)
        assert np.abs(stream.render(SR)).max() > 0.05
        stream.level = 0.0
        stream.render(441)
        assert not stream.render(441).any()
        stream.set_plan(None)
        assert not stream.render(441).any() and stream.piece_at(1.0) is None
    finally:
        stream.close()


@pytest.mark.parametrize("gains, loud", [
    (dict(voice=0.0), False), (dict(drums=0.5, bass=0.0), False), (dict(rest=2.0, drums=0.25), False), (dict.fromkeys(PARTS, 2.0), True)])
@pytest.mark.slow("renders whole walks")
def test_lanes_as_they_are_set(sounding, gains, loud):
    """Written to a file and played, in blocks of any size: each lane softer, louder or silent, and no peak bent."""
    from hz441.audition import KNEE, SR
    from hz441.parts_sound import HEADROOM, PartsStream, _files, part_audio, render_parts, render_shadow

    m, sound = sounding
    w = PartsWalk(m, 0, dataclasses.replace(PATCH, piece=2.0, mix_fit=False))
    w.more(15)
    each = {part: HEADROOM * render_shadow(lane, _files(sound, lane.songs()), (6.0, 10.0), decode=part_audio) for part, lane in w.plan.lanes.items()}
    true = sum(gains.get(part, 1.0) * x for part, x in each.items())
    whole = render_parts(w.plan, sound, (6.0, 10.0), gains=gains)
    assert whole.shape == true.shape and (np.abs(true).max() > KNEE) == loud            # (else this would test nothing)
    assert np.abs(whole).max() <= KNEE + 1e-5 and (loud or np.abs(whole - true).max() < 1e-5)
    quiet = np.abs(true).max(axis=1).reshape(-1, SR // 100).max(axis=1) < 0.3           # far from any peak it is as it was
    far = np.convolve(~quiet, np.ones(41), "same") == 0
    assert np.abs((whole - true).reshape(-1, SR // 100, 2)[far]).max(initial=0) < 1e-5

    stream, sizes = PartsStream(), np.random.default_rng(1).integers(1, 4000, 60)
    try:
        stream.set_plan(w.plan, sound, m.track_ids[:3])
        stream.gains = gains
        stream.seek(6.0)
        stream.prefetch(wait=True)
        done, live = 0, []
        for n in sizes:
            live.append(stream.render(int(n)))
            done += len(live[-1])
            assert len(live[-1]) == n and stream.position == pytest.approx(6.0 + done / SR, abs=1e-4)
        live = np.concatenate(live)[:4 * SR]
        assert np.abs(live[SR // 50:] - whole[SR // 50:len(live)]).max() < 2e-3
    finally:
        stream.close()


@pytest.mark.slow("renders whole walks")
def test_a_lane_turned_off_while_it_plays(sounding):
    """Without a click; and begun again elsewhere, or with another walk, it is as loud as it is set from the first sound on."""
    from hz441.audition import SR
    from hz441.parts_sound import PartsStream

    m, sound = sounding
    w = PartsWalk(m, 0, dataclasses.replace(PATCH, piece=2.0))
    w.more(15)
    alone = dict(drums=0.0, bass=0.0, rest=0.0)                                         # the voice: a tone
    stream = PartsStream()

    def loud(x):
        return np.abs(x).max()

    try:
        stream.gains = alone
        stream.set_plan(w.plan, sound, m.track_ids[:3])
        start = next(p.at for p in w.plan.lanes["voice"].pieces if p.length > 2) + 0.5
        stream.seek(start)
        stream.prefetch(wait=True)
        before = stream.render(SR // 10)
        steepest = np.abs(np.diff(before[600:, 0])).max()
        assert loud(before[600:]) > 0.02
        stream.gains = alone | dict(voice=0.0)
        going = stream.render(4000)
        assert np.abs(np.diff(np.concatenate([before[-1:, 0], going[:, 0]]))).max() < 1.1 * steepest and loud(going[-20:]) < 1e-3
        assert loud(stream.render(4000)) == 0
        stream.gains = alone
        stream.render(10)                                                               # on its way back …
        stream.gains = alone | dict(voice=0.0)
        stream.seek(start)
        assert loud(stream.render(2000)) == 0                                           # … and elsewhere already silent
        stream.gains = {}
        stream.set_plan(w.plan, sound, m.track_ids[:3])
        assert all(lane._gain_now == 1.0 for lane in stream.lanes.values())
        stream.gains = dict(voice=2.0)
        stream.render(1000)
        stream.seek(start)
        assert stream._limiter is None and stream.position == pytest.approx(start, abs=1e-4)
    finally:
        stream.close()


@pytest.mark.slow("renders whole walks")
def test_how_loud_each_lane_is(sounding):
    """What was heard of it in the tenth of a second before a moment; nothing of what was not played."""
    from hz441.audition import SR
    from hz441.parts_sound import PartsStream

    m, sound = sounding
    w = PartsWalk(m, 0, dataclasses.replace(PATCH, piece=2.0))
    w.more(15)
    stream = PartsStream()
    try:
        stream.set_plan(w.plan, sound, m.track_ids[:3])
        stream.seek(6.0)
        stream.prefetch(wait=True)
        assert stream.loudness(6.0) == {}
        stream.render(SR)
        full = stream.loudness(6.8)
        rest = w.plan.lanes["rest"].piece_at(6.5)
        assert full["rest"] == pytest.approx(0.1 ** 2 / 2 * 10 ** (rest.gain_db / 10), rel=0.1)
        assert stream.loudness(5.9) == {} and stream.loudness(9.0) == {}
        stream.gains = dict(bass=0.0, rest=0.5)
        stream.render(SR // 2)
        stream.render(SR // 2)
        now = stream.loudness(7.9)
        assert now["bass"] == 0 and now["rest"] == pytest.approx(full["rest"] / 4, rel=0.1)
        assert stream.loudness(6.8) == full                                             # as it was
        between = stream.loudness(7.05)["rest"]                                         # half of it before the slider was moved
        assert between == pytest.approx(full["rest"] * (1 + 7 / 12) / 2, rel=0.1)       # (on its way to a half all through that block)
        stream.gains = dict(bass=2.0)
        stream.seek(6.0)
        for _ in range(3):
            stream.render(1000)
        assert [end for _, end, _ in stream._powers][:-1] == [first for first, *_ in stream._powers][1:]    # also what the limiter holds
        stream.seek(6.0)
        assert stream.loudness(6.8) == {}
    finally:
        stream.close()


def test_recipes():
    """Written and read again it is the same walk; pieces of songs that are gone or not separated are left out."""
    import json
    from types import SimpleNamespace

    from hz441.parts_walk import from_recipe, to_recipe
    from hz441.walk import recipe_options

    m = material()

    class Space:
        def __contains__(self, t):
            return t in m.track_ids

        def segment_at(self, t, at):
            a = (t - 100) * BEATS
            return int(a + np.searchsorted(m.times[a:a + BEATS], at, side="right") - 1)

    space = Space()
    tracks = {int(t): SimpleNamespace(path=f"/music/{t}.flac", label=f"song {t}") for t in m.track_ids}
    everything = SimpleNamespace(has=lambda t, source: source in PARTS)
    w = PartsWalk(m, 0, dataclasses.replace(PATCH, seed=4), seconds=40)
    w.more(100)
    data = json.loads(json.dumps(to_recipe(w.plan, w.options, tracks, "all")))
    plan, missing = from_recipe(data, space, tracks, everything)
    assert not missing and recipe_options(data) == w.options and plan.beat == w.plan.beat and plan.track_id == 100
    assert plan.grid == w.plan.grid and all(p.laid for p in plan.pieces)
    for a, b in zip(plan.pieces, w.plan.pieces, strict=True):
        a, b = dataclasses.asdict(a), dataclasses.asdict(b)
        assert a.keys() == b.keys() and all(np.allclose(a[k], b[k], equal_nan=True) if k not in ("lane", "source") else a[k] == b[k]
                                              for k in a)
    assert {part: lane.crossfade for part, lane in plan.lanes.items()} == {k: v.crossfade for k, v in w.plan.lanes.items()}
    gone = w.plan.lanes["voice"].pieces[1].track_id
    plan, missing = from_recipe(data, space, {t: v for t, v in tracks.items() if t != gone}, everything)
    assert missing == [f"song {gone}"] and gone not in plan.songs() and len(plan.pieces) < len(w.plan.pieces)
    assert from_recipe(data, space, tracks, SimpleNamespace(has=lambda t, source: t != gone))[1] == missing
    with pytest.raises(ValueError):
        from_recipe({**data, "options": {}}, space, tracks, everything)


def test_another_piece_and_none(songs):
    """A piece re-rolled or removed: the same place and length, another song each time, the rest of the walk untouched, and
    planned on the same."""
    def rows(w, but=()):
        return [(p.lane, p.row, p.at) for p in w.plan.pieces if not any(p is q for q in but)]
    w, same = PartsWalk(songs, 0, PATCH), PartsWalk(songs, 0, PATCH)
    w.more(60)
    same.more(60)
    for part in PARTS:
        old = w.plan.lanes[part].pieces[1]
        before, tried = rows(w, [old]), [old.track_id]
        for _ in range(3):
            new = w.another(old, tried)
            assert (new.at, new.length, new.beats, new.lane) == (old.at, old.length, old.beats, part)
            assert new.track_id not in tried and w.plan.change(old, new) and not w.plan.change(old, new)
            assert rows(w, [new]) == before
            tried.append(new.track_id)
            old = new
        check(songs, w)
        assert w.plan.lanes[part].piece_at(old.at) is old                        # (its times found again)
    # The others' agreement is that with the rest as it is now.
    for p in [q for part in ("bass", "voice") for q in w.plan.lanes[part].pieces[1:]]:
        assert 1 - p.distance == pytest.approx(w._agreement(p), abs=1e-5)
    first = w.plan.lanes["bass"].pieces[0]
    assert "starts" in w.why_not(first) and w.another(first) is None
    assert all(p is q for p, q in zip(w.harmony, w.plan.lanes["rest"].pieces, strict=True))
    # Planned on: from the same draws as without (another drums' piece changes nothing for the others).
    a, b = PartsWalk(songs, 0, PATCH), PartsWalk(songs, 0, PATCH)
    a.more(30)
    b.more(30)
    old = a.plan.lanes["voice"].pieces[1]
    a.plan.change(old, a.another(old))
    state = a.rng.bit_generator.state
    assert state == b.rng.bit_generator.state
    # None in its place: the lane rests, the walk is as long, also at its end and through a recipe's.
    w = PartsWalk(songs, 0, PATCH, seconds=40)
    w.more(60)
    length, last = w.plan.length, w.plan.lanes["drums"].pieces[-1]
    middle = w.plan.lanes["voice"].pieces[1]
    assert w.plan.change(last) and w.plan.change(middle)
    assert w.plan.length == pytest.approx(length) and "voice" not in w.plan.sounding(middle.at + 0.1)
    assert copied(w.plan).length == pytest.approx(length)
    hand = PartsWalk(songs, 0, HAND)
    hand.more(40)
    assert "handover" in hand.why_not(hand.plan.lanes["bass"].pieces[1]) and hand.another(hand.plan.lanes["bass"].pieces[1]) is None


def test_a_stream_goes_on_when_a_piece_changes():
    """What was decoded of the pieces that stay goes on; a piece taken out while it sounds fades out."""
    from hz441.shadow import SR, Piece, ShadowOptions, ShadowPlan, ShadowStream

    pieces = [Piece(float(i), 1.0, i, 0.0, 0.0, 0.0) for i in range(3)]
    calls = []

    def decode(p, path, crossfade):
        calls.append(p.track_id)
        return int(p.at * SR), np.full((int(p.length * SR), 2), 0.1 * (1 + p.track_id), np.float32)

    stream = ShadowStream(decode)
    try:
        stream.set_plan(ShadowPlan(0, ShadowOptions(), list(pieces)), {i: "" for i in range(9)})
        stream.prefetch(wait=True)
        n = SR // 2
        stream.mix(n)
        new = Piece(1.0, 1.0, 7, 0.0, 0.0, 0.0)
        stream.revise(ShadowPlan(0, ShadowOptions(), [pieces[0], new, pieces[2]]))
        assert np.allclose(stream.mix(100), 0.1)                         # what sounds goes on
        stream.prefetch(wait=True)
        assert sorted(calls) == [0, 1, 2, 7]                             # only the new one decoded
        stream.mix(n - 100)
        assert np.allclose(stream.mix(100), 0.8)
        stream.revise(ShadowPlan(0, ShadowOptions(), [pieces[0], pieces[2]]))
        y = stream.mix(1000)[:, 0]
        assert y[0] == pytest.approx(0.8) and y[-1] == 0 and np.abs(np.diff(y)).max() < 0.01     # no click
        assert not stream.mix(1000).any()
    finally:
        stream.close()


def test_a_stream_goes_on_with_another_plan():
    """What the other plan plays soon is decoded before it takes over, by whoever asks; it sounds at once, and nothing else is decoded twice."""
    from hz441.audition import SR
    from hz441.shadow import Piece, ShadowOptions, ShadowPlan, ShadowStream

    pieces = [Piece(4.0 * i, 4.0, i, 0.0, 0.0, 0.0) for i in range(4)]
    calls = []

    def decode(p, path, crossfade):
        calls.append(p.track_id)
        if p.track_id == 8:
            raise OSError
        return int(p.at * SR), np.full((int(p.length * SR), 2), 0.1 * (1 + p.track_id), np.float32)

    stream = ShadowStream(decode)
    try:
        stream.set_plan(ShadowPlan(0, ShadowOptions(), list(pieces)), {i: "" for i in range(9)})
        stream.prefetch(ahead=1, wait=True)
        stream.mix(SR)
        other = [Piece(0.0, 4.0, 5, 0.0, 0.0, 0.0), pieces[1], Piece(8.0, 4.0, 6, 0.0, 0.0, 0.0), Piece(6.0, 1.0, 8, 0.0, 0.0, 0.0),
                 Piece(6.0, 1.0, 11, 0.0, 0.0, 0.0)]
        plan = ShadowPlan(0, ShadowOptions(), other)
        ready = stream.decoded(plan)
        assert calls == [0, 5, 8] and set(ready) == {id(other[0]), id(other[3])} and not len(ready[id(other[3])][1])
        assert np.allclose(stream.mix(100), 0.1)                         # (nothing has changed yet)
        stream.revise(plan, ready)
        y = stream.mix(2000)[:, 0]
        assert y[-1] == pytest.approx(0.6) and np.abs(np.diff(y)).max() < 0.01 and calls == [0, 5, 8]
        assert ShadowStream(decode).decoded(plan) == {}                  # (it knows no files)
    finally:
        stream.close()

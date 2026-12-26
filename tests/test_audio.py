"""Sound: meters, the mixer, excerpts, the shadow voice, frame caches."""

import os

import numpy as np
import pytest

from hz441.embedding import SCALARS

from helpers import ids_by_label


def test_frame_cache_keeps_shown_songs():
    """Songs a panel shows are never dropped, so showing more songs than KEEP cannot make the
    cache evict and re-analyse them in a loop."""
    from hz441.gui.frames import KEEP, FrameCache

    cache = FrameCache(project=None)
    shown = list(range(KEEP + 6))
    cache.want("timelines", shown)
    for t in shown + [100, 101]:                 # as analyses finish, oldest first
        cache._done[t] = object()
        cache._trim()
    assert all(t in cache._done for t in shown)
    cache.want("timelines", [])                  # nothing shown: only KEEP stay, the newest
    assert list(cache._done) == (shown + [100, 101])[-KEEP:]
    cache.shutdown()


def test_meter_readings(project):
    """Meters read the per-frame values at an instant, place scalars as percentiles of the selection
    and components in units of its spread."""
    from hz441.analysis.meters import LibraryScale, SongMeters, spectrum_level
    from hz441.features.frames import analyse_file

    emb = project.load_embedding("all")
    scale = LibraryScale(emb)
    loud = emb.scalar("loudness")[~emb.silent]
    assert scale.percentile("loudness", np.median(loud)) == pytest.approx(0.5, abs=0.05)
    assert scale.percentile("loudness", loud.max() + 1) == 1.0
    assert scale.value_at("loudness", 0.0) == pytest.approx(loud.min())
    z = scale.standardise(emb.coords[~emb.silent])
    assert np.allclose(z.mean(0), 0, atol=1e-3) and np.allclose(z.std(0), 1, atol=1e-3)

    tid = ids_by_label(project, emb)["mixed"]
    ff = analyse_file(project.tracks()[tid].path, project.cfg, beat_seconds=0.5)
    m = SongMeters(ff, project.load_model("all"))
    r = m.at(ff.duration / 2)
    assert r.scalars.shape == (len(SCALARS),) and np.isfinite(r.scalars).all()
    assert r.spectrum.shape == (project.cfg.n_mels,) and r.chroma.shape == (12,)
    assert r.coords.shape == (emb.coords.shape[1],)
    assert 0 <= spectrum_level(r.spectrum).min() and spectrum_level(r.spectrum).max() <= 1
    # Readings past either end stay inside the song.
    assert np.isfinite(m.at(-5).scalars).all() and np.isfinite(m.at(ff.duration + 5).scalars).all()
    # Pitch over octaves: "mixed" plays A3, then A5, then E4 (8 s each).
    for t, note in ((4.0, 57), (12.0, 81), (20.0, 64)):
        r = m.at(t)
        assert r.energy.shape == r.notes.shape == (84,)
        assert 0 <= r.notes.min() and r.notes.max() <= 1 and 0 <= r.energy.min() and r.energy.max() <= 1
        assert 24 + int(np.argmax(r.notes)) == note and r.bass == note
        assert abs(r.register - note) < 1
        # The vector meters: A3, A5 and E4 lie above C3, so there is nearly no bass (the note estimates
        # leak a little below); the timbre outlines are as wide as the spectrum; the modulation
        # spectrum has its 6 × 5 cells.
        assert r.bass_classes.shape == (12,) and float(r.bass_classes.sum()) < 0.1
        assert r.timbre.shape == r.perc_timbre.shape == (project.cfg.n_mels,) and r.modulation.shape == (30,)
        assert np.isfinite(r.timbre).all() and np.isfinite(r.perc_timbre).all()


def test_meter_scales_timbre_chords_and_groove(project):
    """The timbre outline inverts the MFCCs without their level; the chromatic circle's chord keeps its
    shape when transposed; the fixed scales clip; the groove meter shows each place's last beat."""
    import librosa

    from hz441.analysis.meters import (BASS_FULL, MOD_RANGE, TIMBRE_DB, bass_level, chord_shape,
                                       groove_targets, modulation_level, timbre_envelope, timbre_level)
    from hz441.analysis.rhythm_wheel import STEPS, rhythm_scales, rhythm_wheel

    rng = np.random.default_rng(0)
    log_mel = rng.normal(0, 10, (64, 5))                           # (bands, frames), as librosa has it
    full = librosa.feature.mfcc(S=log_mel, n_mfcc=64).T            # every coefficient: an exact inverse
    assert np.allclose(timbre_envelope(full, 64), (log_mel - log_mel.mean(axis=0)).T, atol=1e-3)
    smooth = np.cos(np.linspace(0, 2 * np.pi, 64))[:, None] * 20 + 5   # a smooth outline, 20 coefficients
    env = timbre_envelope(librosa.feature.mfcc(S=smooth, n_mfcc=20).T, 64)[0]
    assert np.corrcoef(env, smooth[:, 0])[0, 1] > 0.99 and abs(env.mean()) < 1e-3

    assert chord_shape(np.eye(12)[[0, 4, 7]].sum(0)) == [0, 4, 7]                 # C major
    d_major = chord_shape(np.eye(12)[[2, 6, 9]].sum(0))
    assert np.array_equal(np.diff(d_major), np.diff([0, 4, 7]))                   # the same triangle, turned
    assert chord_shape(np.zeros(12)) == [] and chord_shape(np.array([1.0] + [0.2] * 11)) == [0]

    assert timbre_level([2 * TIMBRE_DB, -TIMBRE_DB / 2]).tolist() == [1.0, -0.5]
    assert bass_level([BASS_FULL / 2, 1.0]).tolist() == [0.5, 1.0]
    assert modulation_level([MOD_RANGE[0] - 1, MOD_RANGE[1]]).tolist() == [0.0, 1.0]

    emb = project.load_embedding("all")
    tid = int(emb.track_ids[0])
    wheel = rhythm_wheel(emb, tid, rhythm_scales(emb))
    L = wheel.group
    b0 = min(len(wheel.times) - 1, 2 * L + 1)
    t = float(wheel.times[b0] + 0.3 * wheel.durations[b0])          # a third of the way into the beat
    values, hand = groove_targets(wheel, t)
    q0, k0 = int(wheel.place[b0]), int(0.3 * STEPS)
    assert values.shape == (L * STEPS,) and hand == pytest.approx(wheel.hand(t))
    assert np.allclose(values[q0 * STEPS:q0 * STEPS + k0 + 1], wheel.strength[b0, :k0 + 1])   # passed: this beat
    assert np.allclose(values[q0 * STEPS + k0 + 1:(q0 + 1) * STEPS], wheel.strength[b0 - L, k0 + 1:])   # to come
    if q0 > 0:
        assert np.allclose(values[(q0 - 1) * STEPS:q0 * STEPS], wheel.strength[b0 - 1])
    # Just before the next beat its hit shows already, under the hand (each step is centred on its place).
    late, _hand = groove_targets(wheel, float(wheel.times[b0] + 0.97 * wheel.durations[b0]))
    assert late[(q0 + 1) % L * STEPS] == pytest.approx(wheel.strength[b0 + 1, 0])
    assert np.allclose(late[q0 * STEPS + 1:(q0 + 1) * STEPS], wheel.strength[b0, 1:])


def test_meter_ballistics_and_chroma_wheel():
    from hz441.analysis.meters import FIFTHS, Ballistics, chroma_vector

    b = Ballistics(2, rise=0.01, fall=0.3, hold=0.5, drop=1.0)
    b.update(np.array([1.0, 0.5]), 0.05)                  # fast rise
    assert b.value[0] > 0.99 and b.peak[0] == pytest.approx(b.value[0])
    b.update(np.zeros(2), 0.3)                             # slow fall: about 1/e after 0.3 s
    assert 0.3 < b.value[0] < 0.4
    assert b.peak[0] > 0.99                                # peak held
    for _ in range(20):
        b.update(np.zeros(2), 0.1)
    assert b.peak[0] < 0.05 and b.settled(np.zeros(2), eps=0.05)

    c_major = np.zeros(12)
    c_major[[0, 4, 7]] = 1.0                               # C, E, G
    steps, strength = chroma_vector(c_major)
    assert FIFTHS[round(steps) % 12] in (0, 7) and strength > 0.3   # between C and G on the circle
    assert chroma_vector(np.ones(12))[1] < 1e-6            # all alike: no direction


def _tone_deck(freq, level_db, cue=10.0, seconds=60.0, **kw):
    from hz441.audition import SR, Deck

    t = np.arange(int(seconds * SR)) / SR
    x = (10 ** (level_db / 20) * np.sqrt(2) * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    d = Deck(track_id=int(freq), cue=cue, **kw)
    d.audio, d.start = np.column_stack([x, x]), 0.0
    d.measure()
    return d


def test_mixer_switch_keeps_offset_and_follows_alignment():
    from hz441.audition import SR, Mixer

    m = Mixer()
    a, b, c = _tone_deck(220, -20), _tone_deck(330, -20, cue=20.0), _tone_deck(440, -20, cue=5.0)
    for d in (a, b, c):
        m.add(d)
    m.restart()
    m.render(SR)                                              # one second of deck A
    assert m.song_time(a) == pytest.approx(11.0)
    m.switch(1)
    assert m.song_time(b) == pytest.approx(21.0)              # same offset from its cue
    # C is aligned with B at half speed: B time 20 + x matches C time 5 + x/2.
    c.align = (b.id, np.array([20.0, 60.0]), np.array([5.0, 25.0]))
    m.render(SR)
    m.switch(2)
    assert m.song_time(c) == pytest.approx(6.0)               # B at 22 s -> C at 6 s
    m.switch(1)
    assert m.song_time(b) == pytest.approx(22.0)              # and back through the inverse


def test_mixer_crossfade_and_loops_do_not_click():
    from hz441.audition import Mixer

    m = Mixer()
    a, b = _tone_deck(220, -12), _tone_deck(331, -12, loop=0.5)
    m.add(a), m.add(b)
    m.restart()
    out = [m.render(1024)]
    m.switch(1)
    out += [m.render(1024) for _ in range(60)]                # 1.4 s: the 0.5 s loop wraps twice
    y = np.concatenate(out)[:, 0]
    assert np.abs(np.diff(y)).max() < 0.05                    # a step would be ~0.3
    assert 0 <= m.offset(b) < 0.5
    assert np.abs(y).max() <= 1.0


def test_mixer_sequence_mix_and_loudness_matching():
    from hz441.audition import SR, Mixer, TARGET_DB, apply_pan, soft_clip

    quiet, loud = _tone_deck(220, -30), _tone_deck(330, -14)
    assert quiet.loudness == pytest.approx(-30, abs=0.3) and loud.loudness == pytest.approx(-14, abs=0.3)
    m = Mixer()
    m.add(quiet), m.add(loud)
    m.set_mode("sequence")
    m.seq_seconds = 1.0
    levels = []
    for _ in range(int(2.2 * SR / 2048)):
        x = m.render(2048)
        levels.append((m.active, 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)))
    assert {a for a, _ in levels} == {0, 1}                   # took turns
    steady = [db for _, db in levels[5:20]] + [db for _, db in levels[30:]]
    assert np.ptp(steady) < 1.0 and np.mean(steady) == pytest.approx(TARGET_DB, abs=1.0)   # matched
    assert m.offset(m.decks[m.active]) < 1.0                  # each turn starts at the cue

    m.set_mode("mix")
    loud.solo = True
    assert m._targets()[0] == 0 and m._targets()[1] > 0
    loud.solo, quiet.mute = False, True
    assert m._targets()[0] == 0

    left = apply_pan(np.ones((4, 2), np.float32) * [0.5, -0.5], -1.0)
    assert np.allclose(left[:, 1], 0) and np.allclose(left[:, 0], 0.0)    # folded to mono: L+R cancel
    assert np.abs(soft_clip(np.linspace(-3, 3, 101))).max() < 1.0


def test_excerpts_and_beat_loops(project):
    from hz441.audition import SR, beat_loop, decode_excerpt

    emb = project.load_embedding("all")
    tid = ids_by_label(project, emb)["mixed"]
    x = decode_excerpt(project.tracks()[tid].path, 3.0, 5.0)
    assert x.shape == (5 * SR, 2) and x.dtype == np.int16 and np.abs(x).max() > 1000
    times = emb.track_times(tid)
    cue, length = beat_loop(times, float(times[3]) + 0.1, 4)
    assert cue == pytest.approx(times[3]) and length == pytest.approx(times[7] - times[3])


def test_shadow_plan(project):
    from hz441.shadow import PRESETS, ShadowMatcher, ShadowOptions, base_title

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    matcher = ShadowMatcher(emb, project.tracks())
    low, copy = ids["low"], ids["low_copy"]
    assert base_title("Love Of My Life (Live)") == base_title("Love of my life - 2011 Remaster") == "love of my life"

    def check(plan, every=None):
        pieces = plan.pieces
        assert pieces and all(p.track_id != plan.track_id for p in pieces)
        for a, b in zip(pieces, pieces[1:]):
            assert b.at >= a.at + a.length - 1e-4          # in order, no overlaps
        assert all(p.length > 0 and p.start >= 0 for p in pieces)
        if every:   # main pieces start on block boundaries
            rows = emb.rows(plan.track_id)
            starts = {round(float(emb.times[r]), 4) for r in range(rows.start, rows.stop, every)}
            assert all(round(p.at, 4) in starts for p in pieces if not p.fill)

    # Repeats allowed, closeness only: the exact copy under another title, at the same moment.
    plan = matcher.plan(low, ShadowOptions(every=4, no_repeat=0, look_back=0, max_run=0))
    check(plan, every=4)
    from_copy = sum(p.length for p in plan.pieces if p.track_id == copy)
    assert from_copy / sum(p.length for p in plan.pieces) > 0.9
    copy_pieces = [p for p in plan.pieces if p.track_id == copy and not p.fill]
    # the FLAC copy decodes a hair apart, most in the song's quiet last beat (coordinates up to ~3e-3)
    assert all(abs(p.start - p.at) < 0.05 and p.distance < 1e-2 for p in copy_pieces)

    # No repeats: a song is not picked again within the last two blocks (continuations excepted).
    plan = matcher.plan(low, ShadowOptions(every=2, no_repeat=2, look_back=0, fit="free"))
    check(plan, every=2)
    picked = [p.track_id for p in plan.pieces if not p.continued]
    assert all(picked[i] not in picked[max(0, i - 2):i] for i in range(len(picked)))

    # Joins: weighting them keeps the shadow on one passage (its continuation joins perfectly).
    loose = matcher.plan(ids["mixed"], ShadowOptions(every=2, look_back=2, join=0.0, fit="free", no_repeat=0))
    smooth = matcher.plan(ids["mixed"], ShadowOptions(every=2, look_back=2, join=0.9, fit="free", no_repeat=0))
    check(smooth, every=2)
    assert sum(p.continued for p in smooth.pieces) > sum(p.continued for p in loose.pieces)
    # most pieces continue (16–19 of 24 on this five-song fixture, depending on small feature changes)
    # (Most pieces; fewer since the modulation joined "all" (M24): in these test songs the bands the
    # tones leave empty hold only the clicks and a noise floor, whose modulation changes at random
    # from beat to beat. In music it is as smooth as the timbre.)
    assert sum(p.continued for p in smooth.pieces) >= 0.4 * len(smooth.pieces)
    assert all(p.join < 1e-6 for p in smooth.pieces if p.continued)
    capped = matcher.plan(ids["mixed"], ShadowOptions(every=2, look_back=2, join=0.9, fit="free", no_repeat=0,
                                                      max_run=6))
    run = 0
    for p in capped.pieces:                     # a passage is continued for at most 6 beats
        run = run + 2 if p.continued else 2
        assert run <= 6
    assert smooth.piece_at(smooth.pieces[2].at + 0.01) is smooth.pieces[2]
    assert smooth.piece_at(-1.0) is None

    # Variety: reproducible with a seed, different with another.
    a, b, c = (matcher.plan(ids["mixed"], ShadowOptions(every=1, variety=4, look_back=0, no_repeat=0, seed=s))
               for s in (1, 1, 2))
    assert [(p.track_id, p.start) for p in a.pieces] == [(p.track_id, p.start) for p in b.pieces]
    assert [(p.track_id, p.start) for p in a.pieces] != [(p.track_id, p.start) for p in c.pieces]

    # Blocks follow the sound states; silence is not shadowed.
    song = ids["quiet_intro"]
    for b0, n in matcher.blocks(song, ShadowOptions(blocks="states", min_block=1)):
        assert len(set(emb.states[b0:b0 + n])) == 1 and not emb.silent[b0:b0 + n].any()
    blocks = matcher.blocks(song, ShadowOptions(blocks="states", min_block=4, max_block=32))
    assert all(emb.states[b0] != emb.states[b0 - 1] for b0, _ in blocks[1:])
    assert all(n >= 4 for _, n in blocks[:-1])     # a change starts a block only after 4 beats
    plan = matcher.plan(song, ShadowOptions(blocks="states"))
    check(plan)
    assert min(p.at for p in plan.pieces) >= 3.5

    # Adaptive blocks: between min and max beats, covering every audible beat once.
    opts = ShadowOptions(blocks="adaptive", min_block=3, max_block=8)
    blocks = matcher.blocks(low, opts)
    assert all(3 <= n <= 8 for _, n in blocks[:-1]) and len({n for _, n in blocks}) > 1
    rows = emb.rows(low)
    covered = sorted(r for b0, n in blocks for r in range(b0, b0 + n))
    assert covered == [r for r in range(rows.start, rows.stop) if not emb.silent[r]]
    check(matcher.plan(low, opts))

    # Cut and fill: fills start where a shorter passage ended, from another song.
    plan = matcher.plan(ids["high"], ShadowOptions(every=1, fit="cut_fill"))
    check(plan, every=1)
    for p0, p1 in zip(plan.pieces, plan.pieces[1:]):
        if p1.fill:
            assert abs(p1.at - (p0.at + p0.length)) < 1e-4 and p1.track_id != p0.track_id

    # Presets all plan; crossfade in beats becomes seconds of the playing song's beat.
    for opts in PRESETS.values():
        check(matcher.plan(low, opts))
    dj = matcher.plan(low, PRESETS["DJ"])
    assert dj.crossfade == pytest.approx(float(np.median(emb.durations[emb.rows(low)])))

    # A pool without other songs gives no shadow.
    assert not ShadowMatcher(emb, project.tracks(), pool=[low]).plan(low).pieces


def test_shadow_render(project):
    from hz441.audition import SR, soft_clip
    from hz441.shadow import ShadowMatcher, ShadowOptions, render, render_shadow

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    tracks = project.tracks()
    paths = {t: tracks[t].path for t in tracks}
    plan = ShadowMatcher(emb, tracks).plan(ids["low"], ShadowOptions(every=4))
    shadow = render_shadow(plan, paths, (4.0, 10.0))
    assert shadow.shape == (6 * SR, 2) and np.isfinite(shadow).all() and np.abs(shadow).max() > 0.01
    mix = render(plan, paths, (4.0, 10.0), level_db=8.0, pan=0.7)
    assert mix.shape == (6 * SR, 2) and np.isfinite(mix).all()
    # Panned right: the shadow is louder on the right than the (centred) song alone.
    alone = render(plan, paths, (4.0, 10.0), level_db=200.0)
    extra = mix - alone
    assert np.sqrt((extra[:, 1] ** 2).mean()) > 2 * np.sqrt((extra[:, 0] ** 2).mean())
    # Balance gains (as exported): the song off leaves the shadow alone; the whole song by default.
    from hz441.shadow import render_alone

    from hz441.audition import apply_pan

    only = render(plan, paths, (4.0, 10.0), pan=0.7, gains=(0.0, 1.0))
    assert np.abs(only - soft_clip(apply_pan(shadow, 0.7))).max() < 1e-5
    whole = render(plan, paths)
    assert abs(len(whole) / SR - tracks[ids["low"]].duration) < 0.1
    alone = render_alone(plan, paths)
    assert len(alone) <= len(whole) + SR and np.abs(alone).max() > 0.01


def test_shadow_stream(project):
    """The live stream renders what the offline renderer does, follows seeks, and stays silent
    (then fades in) for pieces not decoded yet."""
    from hz441.audition import SR, soft_clip
    from hz441.shadow import (ENTER_FADE, ShadowMatcher, ShadowOptions, ShadowStream, balance_gains,
                                      render_shadow)

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    tracks = project.tracks()
    paths = {t: tracks[t].path for t in tracks}
    plan = ShadowMatcher(emb, tracks).plan(ids["low"], ShadowOptions(every=4))
    offline = soft_clip(render_shadow(plan, paths, (4.0, 8.0)))      # the live voice soft-clips

    stream = ShadowStream()
    stream.set_plan(plan, paths)
    stream.level, stream.pan = 1.0, 0.0
    stream.seek(4.0)
    stream.prefetch(wait=True)
    live = np.concatenate([stream.render(3528) for _ in range(50)])      # 80 ms blocks: 4 s
    assert live.shape == offline.shape
    # The first piece starts part-way (seek): faded in; the rest is the same sound.
    assert np.abs(live[ENTER_FADE:] - offline[ENTER_FADE:]).max() < 1e-3
    assert abs(stream.position - 8.0) < 1e-6

    # A seek back plays that moment again; pieces left far behind are forgotten.
    stream.seek(5.0)
    stream.prefetch(wait=True)
    again = stream.render(SR)
    assert np.abs(again[ENTER_FADE:] - offline[SR + ENTER_FADE:2 * SR]).max() < 1e-3

    # Nothing decoded yet: silence, not an error.
    cold = ShadowStream()
    cold.set_plan(plan, paths)
    cold.seek(4.0)
    assert np.abs(cold.render(1024)).max() == 0.0
    # Level and pan: off, and all to the right.
    stream.seek(4.0)
    stream.prefetch(wait=True)
    stream.level = 0.0
    stream.render(4096)                       # (ramps down over this block)
    assert np.abs(stream.render(4096)).max() == 0.0
    stream.level, stream.pan = 1.0, 1.0
    stream.render(4096)
    right = stream.render(SR)
    assert np.abs(right[:, 0]).max() == 0.0 and np.abs(right[:, 1]).max() > 0.01
    # A new plan drops the old pieces.
    stream.set_plan(None)
    assert np.abs(stream.render(1024)).max() == 0.0
    stream.close()
    cold.close()

    # Balance: both full in the middle, one voice down towards each end, off at the ends.
    assert balance_gains(0.0) == (1.0, 1.0)
    assert balance_gains(-1.0) == (1.0, 0.0) and balance_gains(1.0) == (0.0, 1.0)
    song, shadow = balance_gains(-0.5)
    assert song == 1.0 and abs(shadow - 10 ** (-15 / 20)) < 1e-9          # halfway: 15 dB down
    song, shadow = balance_gains(0.5)
    assert abs(song - 10 ** (-15 / 20)) < 1e-9 and shadow == 1.0


def test_frames_prefetched_for_a_walks_next_pieces(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time
    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication

    from hz441.features.frames import FrameFeatures
    from hz441.gui import frames as frames_mod

    QApplication.instance() or QApplication([])
    asked = []

    def fake(path, cfg, beat, span=None, song=None):
        asked.append((path, span, song))
        return FrameFeatures(frame_rate=10.0, start=span[0] - 2 if span else 0.0, span=span)

    monkeypatch.setattr(frames_mod, "analyse_file", fake)
    store = SimpleNamespace(frame_song=lambda t: {"tuning": 0.1 * t})
    project = SimpleNamespace(cfg=None, store=store,
                              tracks=lambda: {t: SimpleNamespace(path=f"song{t}") for t in range(5)})
    cache = frames_mod.FrameCache(project)

    def wait(n):
        for _ in range(100):
            if len(asked) >= n:
                break
            time.sleep(0.01)
        time.sleep(0.05)

    cache.prefetch([(1, 10.0, 18.0)])                            # nobody follows the playing song
    time.sleep(0.1)
    assert asked == []
    cache.follow("meters", True)
    cache.prefetch([(1, 10.0, 18.0), (2, 30.0, 34.0)])
    assert cache.pending_at(1, 12.0) or cache.at(1, 12.0) is not None
    wait(2)
    assert sorted((p, s) for p, s, _ in asked) == [("song1", (10.0, 18.0)), ("song2", (30.0, 34.0))]
    assert dict((p, song) for p, _, song in asked)["song2"] == {"tuning": 0.2}   # the stored song values
    assert cache.at(1, 12.0).span == (10.0, 18.0)                  # the excerpt covering the moment
    assert cache.at(1, 40.0) is None and not cache.pending_at(1, 40.0)   # elsewhere: the whole song
    cache.prefetch([(1, 11.0, 17.0)])                              # within one already there: not again
    time.sleep(0.1)
    assert len(asked) == 2
    cache.follow("meters", False)
    cache.shutdown()


@pytest.mark.parametrize("seconds", [0.5, 3.0, 9.0])
def test_going_to_a_place_in_an_ogg_file(tmp_path, seconds):
    """Into its last page libsndfile jumps up to 1024 frames off."""
    import soundfile as sf

    from hz441.audio import go_to

    n = int(seconds * 44100) + 36
    x = 0.1 * np.sin(2 * np.pi * 80 * np.arange(n) / 44100) + np.random.default_rng(1).normal(0, 0.001, n)
    sf.write(tmp_path / "x.ogg", x, 44100, format="OGG", subtype="VORBIS")
    whole = sf.read(tmp_path / "x.ogg", dtype="float32")[0]
    wrong = 0
    for at in [0, *np.random.default_rng(2).integers(1, n, 12), n - 10, n, n + 10]:
        with sf.SoundFile(tmp_path / "x.ogg") as file:
            go_to(file, int(at))
            assert np.array_equal(file.read(3000, dtype="float32"), whole[at:at + 3000])
            go_to(file, 0)                          # and back
            assert np.array_equal(file.read(100, dtype="float32"), whole[:100])
            file.seek(min(int(at), n))
            wrong += not np.array_equal(file.read(3000, dtype="float32"), whole[at:at + 3000])
    assert wrong                                    # (if not, libsndfile was mended, and `go_to` can go)


def test_without_ffmpeg_the_same_sound(tmp_path, monkeypatch):
    import shutil

    import soundfile as sf

    from hz441.audio import load_audio
    from hz441.audition import decode_excerpt

    x = 0.1 * np.sin(2 * np.pi * np.outer(np.arange(3 * 44100) / 44100, [220, 330])).astype(np.float32)
    sf.write(tmp_path / "x.wav", x, 44100, subtype="FLOAT")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert np.array_equal(load_audio(tmp_path / "x.wav", 44100, 1.0, 0.5, stereo=True), x[44100:66150].T)
    assert np.allclose(load_audio(tmp_path / "x.wav", 44100), x.mean(axis=1), atol=1e-7)
    assert np.abs(decode_excerpt(tmp_path / "x.wav", 1.0, 0.5) / 32767 - x[44100:66150]).max() < 1e-4


def test_as_many_channels_as_there_are(tmp_path):
    """One channel gives two that are as loud, and more than two are made two."""
    import soundfile as sf

    from hz441.audio import load_audio

    x = 0.1 * np.sin(2 * np.pi * 220 * np.arange(44100) / 44100).astype(np.float32)
    for channels in (1, 2, 6):
        sf.write(tmp_path / f"{channels}.wav", np.stack([x] * channels, axis=1), 44100, subtype="FLOAT")
        y = load_audio(tmp_path / f"{channels}.wav", 44100, stereo=True)
        assert y.shape == (2, 44100) and y.dtype == np.float32 and y.flags["C_CONTIGUOUS"] and y.flags.writeable
        assert channels > 2 or np.array_equal(y, [x, x])

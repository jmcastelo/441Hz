"""Analysis of songs: novelty, statistics, summaries, the song map, structure, forms, recurrence."""

import dataclasses
import os

import numpy as np
import pytest

from hz441 import Project
from hz441.analysis import novelty, run_lengths, self_similarity
from hz441.embedding import SCALARS, STANDARD_SPACES

from helpers import LAYOUTS, ids_by_label, leaky_energy


def test_novelty_peaks_at_section_change():
    a = np.tile([1.0, 0.0, 0.0], (40, 1))
    b = np.tile([0.0, 1.0, 0.0], (40, 1))
    x = np.vstack([a, b]) + 0.01 * np.random.default_rng(0).standard_normal((80, 3))
    nov = novelty(self_similarity(x), kernel_size=16)
    assert abs(int(np.argmax(nov)) - 40) <= 2


CUTS = np.array([0, 3, 4, 11, 12, 30])


def test_similarity_made_small():
    """Each point the mean of what it stands for; with a point for each beat, the matrix itself."""
    from hz441.analysis.similarity import pooled_similarity

    x = np.random.default_rng(0).standard_normal((40, 5))
    whole, small = self_similarity(x), pooled_similarity(x, CUTS)
    ends = [*CUTS[1:], 40]
    assert np.allclose(small, [[whole[a:b, c:d].mean() for c, d in zip(CUTS, ends)] for a, b in zip(CUTS, ends)])
    assert np.allclose(pooled_similarity(x, np.arange(40)), whole)


def test_a_recurrence_plot_made_small():
    """Each point the share of its pairs that recur, whichever comes first; with a point for each beat, the plot itself."""
    from hz441.analysis.recurrence import pairs, shares

    r = np.random.default_rng(0).random((40, 40)) < 0.2
    r = np.triu(r, 1) | np.triu(r, 1).T
    found, ends = pairs(r), [*CUTS[1:], 40]
    assert (found[0] < found[1]).all() and found.shape == (2, r.sum() // 2)
    assert np.allclose(shares(found, CUTS, 40), [[r[a:b, c:d].mean() for c, d in zip(CUTS, ends)] for a, b in zip(CUTS, ends)])
    assert np.array_equal(shares(found, np.arange(40), 40), r)
    late = shares(found, np.array([10, 20]), 40)                        # what is before the first is in none
    assert np.allclose(late, [[r[10:20, 10:20].mean(), r[10:20, 20:].mean()], [r[20:, 10:20].mean(), r[20:, 20:].mean()]])
    assert not shares(np.zeros((2, 0), np.int32), CUTS, 40).any()


def test_the_pairs_of_a_song():
    """Those of the plot that is measured, but by the beats of the song, the silent ones too; none for a song too short."""
    from types import SimpleNamespace

    from hz441.analysis.recurrence import MIN_BEATS, recurrence, song_pairs

    x = np.random.default_rng(0).standard_normal((MIN_BEATS + 40, 4))
    silent = np.zeros(len(x), bool)
    silent[10:20] = True
    space = SimpleNamespace(coords=x, silent=silent, rows=lambda _t: slice(5, len(x)))
    plot = np.zeros((len(x) - 5,) * 2, bool)
    audible = np.flatnonzero(~silent[5:])
    plot[np.ix_(audible, audible)] = recurrence(x[5:][audible])[0]
    found = song_pairs(space, 0)
    assert {tuple(p) for p in found.T.tolist()} == {(a, b) for a, b in np.argwhere(plot).tolist() if a < b} and found.size
    silent[:45] = True
    assert song_pairs(space, 0) is None


def test_run_lengths():
    states, lengths = run_lengths(np.array([3, 3, 1, 1, 1, 2, 3]))
    assert states.tolist() == [3, 1, 2, 3]
    assert lengths.tolist() == [2, 3, 1, 1]


def test_song_stats():
    from hz441.analysis.song_stats import (BY_KEY, KEYS, STATS, pooled_sections, profile, sections, signed_steps,
                                           song_stats)
    from hz441.analysis.state_names import MAJOR, MINOR
    from hz441.embedding.measures import SCALARS
    from hz441.embedding.model import Embedding

    def key(profile_, tonic, n):
        p = np.roll(profile_, tonic) - profile_.min() * 0.9
        return np.tile(p / p.sum(), (n, 1))

    # Song 10: C major (80 beats) then G major (48), parts A40 B40 A48, a steady 120 BPM.
    # Song 20: A minor (96 beats), parts A48 B48, speeding up from 0.6 to 0.4 s a beat.
    # Song 30: every pitch class alike (no key), 40 beats. Song 40: 8 beats (too short for anything).
    pc = np.vstack([key(MAJOR, 0, 80), key(MAJOR, 7, 48), key(MINOR, 9, 96), np.full((40, 12), 1 / 12),
                    key(MAJOR, 0, 8)])
    n = len(pc)
    offsets = np.array([0, 128, 224, 264, 272])
    durations = np.concatenate([np.full(128, 0.5), np.linspace(0.6, 0.4, 96), np.full(48, 0.5)]).astype(np.float32)
    times = np.zeros(n, np.float32)
    for a, b in zip(offsets[:-1], offsets[1:]):
        times[a:b] = np.concatenate([[0], np.cumsum(durations[a:b - 1])])
    parts = np.concatenate([np.zeros(40), np.ones(40), np.zeros(48), np.zeros(48), np.ones(48),
                            np.zeros(40), np.zeros(8)]).astype(np.int8)
    states = (np.arange(n) // 8 % 3).astype(np.int32)
    scalars = np.zeros((n, len(SCALARS)), np.float32)
    scalars[:, SCALARS.index("loudness")] = np.where(np.arange(n) < 128, np.linspace(-30, -10, n), -20)
    scalars[:, SCALARS.index("brightness")] = 10.0
    form = np.array([[0.5, 2.8, 3.0], [0.4, 2.0, 1.9], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], np.float32)   # FORM_MEASURES order
    # In the space, song 10 is a loop (16 beats played 8 times) and song 20 four held sounds.
    g = np.random.default_rng(3)
    coords = 0.02 * g.normal(size=(n, 2))
    coords[:128] += np.tile(g.normal(size=(16, 2)) * 3, (8, 1))
    coords[128:224] += np.repeat(g.normal(size=(4, 2)) * 3, 24, axis=0)
    coords = coords.astype(np.float32)
    emb = Embedding(name="t", measures=("timbre",), coords=coords,
                    track_ids=np.array([10, 20, 30, 40]), offsets=offsets, times=times, durations=durations,
                    explained_variance_ratio=np.ones(2, np.float32), silent=np.zeros(n, bool),
                    composition=np.ones((2, 1)), scalar_corr=np.zeros((2, 3)), states=states,
                    state_centers=np.zeros((3, 2)), scalars=scalars, parts=parts, form=form,
                    pitch_classes=pc.astype(np.float16))
    st = song_stats(emb, {"bass": {10: 0.4}, "loudness_smoothness": {10: 1.25, 20: 0.7}, "jitter": {10: 6.25},
                          "tune_pitch": {10: 69.0}, "tune_returns": {10: 0.364}})
    assert len(STATS) == len(set(KEYS)) == 39 and all(s.tip for s in STATS)
    assert st.values.shape == (4, 39) and st.row(30) == 2 and st.row(99) == -1

    def v(tid, k):
        return st.values[st.row(tid), KEYS.index(k)]

    assert st.homes.tolist()[:3] == [0, 0, -1]                         # C, A minor (with C), none
    assert 0.5 < v(10, "home_share") < 0.75 and v(10, "places") == 2 and v(10, "major") > 0
    assert 0.4 < v(10, "key_changes") < 2.5                             # one change in about a minute
    assert v(20, "major") < 0 and v(20, "home_share") > 0.9
    assert v(10, "sections") == 3 and v(10, "section_beats") == 40 and v(20, "section_beats") == 48
    assert np.isclose(v(10, "bpm"), 120) and v(10, "unsteadiness") == 0 and abs(v(10, "drift")) < 1e-6
    assert v(20, "drift") > 10                                          # faster and faster
    assert np.isclose(v(10, "repetition"), 0.5) and np.isclose(v(20, "parts_per_minute"), 1.9)
    assert np.isclose(v(10, "dynamic_range"), np.subtract(*np.percentile(np.linspace(-30, -10, n)[:128], [90, 10])))
    assert v(10, "state_changes") > 0 and np.isclose(v(10, "bass"), 0.4) and np.isnan(v(20, "bass"))
    assert v(10, "loudness_smoothness") == 1.25 and np.isnan(v(30, "brightness_smoothness"))
    assert v(10, "jitter") == 6.25 and np.isnan(v(20, "jitter")) and BY_KEY["jitter"].text(6.25) == "6.2 ms"
    assert BY_KEY["tune_pitch"].text(v(10, "tune_pitch")) == "A4"
    assert np.isnan(v(20, "tune_pitch")) and BY_KEY["tune_pitch"].text(np.nan) == "–"
    assert BY_KEY["tune_returns"].text(v(10, "tune_returns")) == "36 %" and np.isnan(v(10, "bass_returns"))
    # Recurrence: the loop repeats and does not stay; the held sounds stay and hardly repeat; song 30 (40
    # beats) is too short.
    assert v(10, "repeats") > 0.5 and v(10, "stays") < 0.1 and v(10, "repeat_length") > 4
    assert v(20, "repeats") < 0.1 and v(20, "stays") > v(10, "stays")
    assert np.isnan(v(30, "repeats")) and np.isnan(v(30, "stays")) and np.isfinite(v(30, "bpm"))
    # The same songs in another space (the loop's beats shuffled): other recurrence statistics, the rest alike.
    other = song_stats(dataclasses_replace(emb, coords=np.vstack([g.permutation(coords[:128]), coords[128:]])))
    assert other.values[0, KEYS.index("repeats")] < v(10, "repeats") / 2
    assert np.isclose(other.values[0, KEYS.index("bpm")], v(10, "bpm"))
    assert BY_KEY["repeats"].group == "Recurrence" and BY_KEY["repeat_length"].text(5.46) == "5.5 beats"
    assert BY_KEY["loudness_smoothness"].group == "Sound" and BY_KEY["stays"].text(0.123) == "0.12"
    assert v(30, "clear") == 0 and np.isnan(v(30, "home_share")) and np.isnan(v(30, "major"))
    assert np.isfinite(v(30, "bpm")) and np.isnan(st.values[3]).all()   # song 40: too short
    # A long lead-in and a tail of 30 s are no beats: a steady song's drift stays 0.
    ends = durations.copy()
    ends[[0, 127]] = 5.0, 30.0
    late = times.copy()
    late[1:128] += 4.5
    tail = song_stats(dataclasses_replace(emb, durations=ends, times=late))
    assert abs(tail.values[0, KEYS.index("drift")]) < 1e-6 and np.isclose(tail.values[0, KEYS.index("bpm")], 120)
    # Nor are the beats carried on through a held ending, whatever their length.
    pulse = np.ones(n, bool)
    pulse[90:128] = False
    held = durations.copy()
    held[90:128] = 0.8
    carried = song_stats(dataclasses_replace(emb, durations=held, pulse=pulse))
    assert abs(carried.values[0, KEYS.index("drift")]) < 1e-6 and carried.values[0, KEYS.index("unsteadiness")] == 0
    # Sections with their places: song 10's B (G major) one step up from home.
    secs = sections(emb, st, 10)
    assert [(s.letter, s.beats) for s in secs] == [(0, 40), (1, 40), (0, 48)]
    assert secs[0].place == 0 and secs[0].offset == 0 and secs[2].offset == 1
    assert np.isclose(secs[1].start, 20.0) and np.isclose(secs[1].seconds, 20.0)
    assert sections(emb, st, 30)[0].offset is None
    offs, lens = pooled_sections(emb, st, [10, 20])
    assert sorted(lens.tolist()) == [40, 40, 48, 48, 48] and 1 in offs.tolist() and len(offs) <= 5
    assert signed_steps(11, 0) == -1 and signed_steps(6, 0) == -6 and signed_steps(5, 0) == 5
    # Profiles: a selection equal to its reference sits at the 50th percentile; a louder one at the top.
    rows = {r.key: r for r in profile(st.values, st.values)}
    assert rows["duration"].percentile == 50                          # distinct values: the middle
    assert all(25 <= r.percentile <= 75 for r in rows.values())       # ties at the median: mid-rank
    loud = st.values.copy()
    loud[:, KEYS.index("loudness")] = 0.0
    top = profile(loud[:3], st.values)[0]
    assert top.key == "loudness" and top.percentile == 100
    assert BY_KEY["bpm"].text(120.4) == "120 BPM" and BY_KEY["home_share"].text(np.nan) == "–"
    assert BY_KEY["drift"].text(2.5) == "+2.50 % / min"
    # Without pitch classes the key statistics are missing, the rest as before.
    bare = song_stats(dataclasses_replace(emb, pitch_classes=None))
    assert np.isnan(bare.values[:, KEYS.index("clear")]).all() and (bare.homes == -1).all()
    assert np.isclose(bare.values[0, KEYS.index("bpm")], 120)


def dataclasses_replace(obj, **kw):
    return dataclasses.replace(obj, **kw)


def test_section_boundaries_and_time_grid():
    from hz441.analysis import section_boundaries, time_grid

    times = np.arange(80) * 0.5
    a = np.tile([1.0, 0.0, 0.0], (40, 1))
    b = np.tile([0.0, 1.0, 0.0], (40, 1))
    x = np.vstack([a, b]) + 0.01 * np.random.default_rng(0).standard_normal((80, 3))
    bounds = section_boundaries(novelty(self_similarity(x), kernel_size=16), times, min_gap=4.0)
    assert len(bounds) == 1 and abs(bounds[0] - 20.0) <= 1.0
    idx, width = time_grid(np.array([0.0, 1.0, 3.0]), end=4.0, max_bins=8)
    assert width == 0.5 and idx.tolist() == [0, 0, 1, 1, 1, 1, 2, 2]


def test_alignment_recovers_a_time_stretch():
    from hz441.analysis import align

    rng = np.random.default_rng(0)
    # Song A: 6 distinct sections of 20 segments; B: the same sections, each 1.5x longer.
    sections = rng.normal(size=(6, 8)) * 3
    a = np.repeat(sections, 20, axis=0) + 0.1 * rng.normal(size=(120, 8))
    b = np.repeat(sections, 30, axis=0) + 0.1 * rng.normal(size=(180, 8))
    ta, tb = np.arange(120) * 0.5, np.arange(180) * 0.5
    al = align(a, ta, b, tb)
    assert not al.subsequence
    for k in range(1, 6):  # section starts line up: A at 10k s <-> B at 15k s
        assert al.b_at(10.0 * k + 5.0) == pytest.approx(15.0 * k + 7.5, abs=3.0)
    assert al.distance < 0.5

    # A short excerpt (sections 2-3 of B) is found inside B as a subsequence.
    excerpt = b[60:120] + 0.1 * rng.normal(size=(60, 8))
    sub = align(excerpt, np.arange(60) * 0.5, b, tb)
    assert sub.subsequence
    assert sub.path_b[0] == pytest.approx(30.0, abs=2.0) and sub.path_b[-1] == pytest.approx(59.5, abs=2.0)


def test_timeline_series(project):
    from hz441.analysis.timeline import Series, SongContext, resample, smooth, song_series, track_keys
    from hz441.features.frames import analyse_file

    emb = project.load_embedding("all")
    tid = ids_by_label(project, emb)["mixed"]
    ctx = SongContext(tid, emb, lambda n: emb, lambda n: project.load_model(n), project.store)
    n = emb.rows(tid).stop - emb.rows(tid).start
    keys = [k for _, entries in track_keys([]) for _, k in entries]
    kinds = {}
    for key in keys:
        s = song_series(key, ctx)
        kinds[key] = s.kind
        assert len(s.times) == len(s.values) and s.duration == pytest.approx(ctx.duration)
        if key not in ("novelty",):
            assert len(s.times) == n            # per beat: one value per segment
    assert kinds["spectrogram"] == kinds["measure:harmony"] == "image"
    assert kinds["states"] == "strip" and kinds["measure:loudness"] == kinds["pc:@:0"] == "curve"
    form = song_series("form", ctx)                                  # each beat's part letter (A = 0)
    assert kinds["form"] == "form" and np.array_equal(form.values, emb.parts[emb.rows(tid)])
    assert resample(form, np.zeros(1), np.array([-1.0]))[0] == -2  # outside the song
    assert song_series("measure:harmony", ctx).rows[0] == "C"
    mod = song_series("measure:modulation", ctx)                     # 6 bands of 5 rates
    assert kinds["measure:modulation"] == "image" and mod.values.shape == (n, 30)
    assert mod.rows[0] == "30–150 Hz · 1.5–3 Hz" and mod.rows[-1] == "6k–11k Hz · 24–48 Hz"
    assert kinds["measure:mod_depth"] == kinds["measure:mod_rate"] == "curve"

    ctx.frames = analyse_file(project.tracks()[tid].path, project.cfg)
    fine = song_series("pc:@:0", ctx, per_frame=True)
    assert fine.per_frame and len(fine.values) == ctx.frames.n_frames > 5 * n
    assert song_series("spectrogram", ctx, per_frame=True).values.shape[1] == 128
    assert song_series("measure:modulation", ctx, per_frame=True).values.shape == (ctx.frames.n_frames, 30)
    # Pitch over octaves, per beat and per frame: "mixed" plays A3, then A5, then E4.
    for per_frame in (False, True):
        notes = song_series("notes", ctx, per_frame=per_frame)
        energy = song_series("pitch_energy", ctx, per_frame=per_frame)
        assert notes.kind == energy.kind == "image" and notes.rows[0] == "C1" and energy.unit == "dB"
        assert notes.values.shape[1] == energy.values.shape[1] == 84 and (notes.values >= 0).all()
        third = len(notes.values) // 3
        found = [notes.rows[int(np.argmax(notes.values[i * third + third // 4: (i + 1) * third - third // 4].mean(0)))]
                 for i in range(3)]
        assert found == ["A3", "A5", "E4"], (per_frame, found)
        line = song_series("tune", ctx, per_frame=per_frame)         # the tune follows them, as MIDI numbers
        assert line.kind == "curve" and len(line.values) == len(notes.values)
        assert [np.nanmedian(line.values[i * third + third // 4: (i + 1) * third - third // 4])
                for i in range(3)] == [57, 81, 64]
        # Harmonic change: none from A3 to A5 (one pitch class), a step from A to E; same scale per frame.
        change = song_series("measure:harmonic_change", ctx, per_frame=per_frame)
        part = [change.values[i * third + third // 4: (i + 1) * third - third // 4] for i in range(3)]
        jump_ae = change.values[2 * third - third // 4: 2 * third + third // 4].max()
        assert part[1].max() < 0.2 and jump_ae > 0.5, (per_frame, part[1].max(), jump_ae)

    loud = song_series("measure:loudness", ctx)
    smoothed = smooth(loud, 4.0)
    assert np.diff(smoothed.values).std() < np.diff(loud.values).std()
    rows = Series("image", np.arange(6.0), np.array([[60, 1], [60, 1], [np.nan] * 2, [72, 1], [72, 1], [72, 1]],
                                                    np.float32), 6.0, "")
    held = smooth(rows, 3.0).values                                  # an image's too
    assert np.isnan(held[2]).all() and held[1].tolist() == [60, 1] and held[4].tolist() == [72, 1]
    gaps = Series("curve", np.arange(6.0), np.array([60, 60, np.nan, 72, 72, 72], np.float32), 6.0, "")
    held = smooth(gaps, 3.0).values                                  # gaps stay, and pull nothing towards 0
    assert np.isnan(held[2]) and held[[0, 1, 3, 4]].tolist() == [60, 60, 72, 72]
    # Resampling onto another time axis: halfway through the song, outside it nothing.
    grid = np.array([0.0, 1.0, 2.0])
    out = resample(loud, grid, np.array([ctx.duration / 2, np.nan, ctx.duration + 5]))
    assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isnan(out[2])
    strip = resample(song_series("states", ctx), grid, np.array([1.0, np.nan, -1.0]))
    assert strip[0] >= -1 and strip[1] == strip[2] == -2


def test_song_summaries(project):
    from hz441.analysis.profiles import ProfileStore, weighted_quantiles
    from hz441.features.pitch import note_name as note_of

    v = np.array([1.0, 2.0, 3.0, 100.0])
    assert weighted_quantiles(v, np.array([1.0, 1.0, 1.0, 0.0]), [0.5])[0] == pytest.approx(2.0)   # weight 0 ignored
    assert weighted_quantiles(np.array([np.nan, 5.0]), np.ones(2), [0.1, 0.9]).tolist() == [5.0, 5.0]

    ids = project.analysed_ids()
    prof = project.song_profiles()
    assert prof.track_ids.tolist() == ids and prof.values.shape == (len(ids), len(prof.stats))
    assert np.isnan(prof.column("jitter")).all() and prof.stat("jitter").fmt(np.nan) == "–"    # songs too short
    labels = {project.label(t): t for t in ids}
    low, high = prof.row(labels["low"]), prof.row(labels["high"])
    j = {s.key: i for i, s in enumerate(prof.stats)}
    assert high[j["brightness.median"]] > low[j["brightness.median"]]       # 880 Hz brighter than 110 Hz
    for row in (low, high):
        assert row[j["loudness.p10"]] <= row[j["loudness.median"]] <= row[j["loudness.p90"]]
        assert row[j["harmony.0"]] == pytest.approx(row[[j[f"key.{p}"] for p in range(12)]].max())
        assert sum(row[j[f"key.{p}"]] for p in range(12)) == pytest.approx(1.0, abs=1e-4)
        assert 0 <= row[j["harmony.clarity"]] <= 1
    # Pitch: low (A2, E3, A3) against high (A5, E6, B5); only the low song has a bass, on A.
    assert high[j["register.median"]] - low[j["register.median"]] > 24
    assert note_of(low[j["register.p10"]]) == "A2" and note_of(high[j["register.p90"]]) == "E6"
    for row in (low, high):
        assert sum(row[j[f"pitch.octave.{o}"]] for o in range(7)) == pytest.approx(1.0, abs=1e-4)
    assert low[j["bass.amount"]] > 0.15 and high[j["bass.amount"]] < 0.02
    assert max(range(12), key=lambda p: low[j[f"bass.{p}"]]) == 9
    assert prof.stat("register.median").fmt(57.0) == "A3"
    assert prof.stat("brightness.median").fmt(np.log2(1000.0)) == "1000 Hz"
    assert prof.stat("duration").fmt(125.0) == "2:05"
    assert len(prof.columns_of("spectrum")) == project.cfg.n_mels
    assert len(prof.columns_of("modulation")) == 30                    # its mean, band by band
    assert prof.stat("modulation.0").label == "Modulation, 30–150 Hz · 1.5–3 Hz"
    assert prof.stat("modulation.0").fmt(np.log10(0.125)) == "35.4 %"
    assert prof.stat("mod_rate.median").fmt(np.log2(5.0)) == "5.0 Hz"
    assert prof.stat("mod_depth.median").fmt(np.log10(0.35)) == "35 %"

    # Stored once, reused, and recomputed only for songs whose features changed.
    store = ProfileStore(project.store)
    assert store.path.exists() and store.stale(ids) == []
    t = labels["low"]
    path = project.store.path(t)
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 10))
    assert store.stale(ids) == [t]
    again = store.get(ids)
    assert np.allclose(again.values, prof.values, equal_nan=True) and store.stale(ids) == []
    store.forget([t])
    assert ProfileStore(project.store).stale(ids) == [t]          # forgetting is stored
    assert t in store.get(ids)                                    # and the song is summarised again


def test_tune():
    from hz441.analysis.tune import CLEAR, CLUES, HIGH, LOW, MIN_BEATS, WEIGHTS, clues, tune, tune_pitch

    low = 24                                                         # MIDI of the first note, C1
    melody = np.repeat([60, 62, 64, 65, 67, 65, 64, 62], 8)          # steps, 8 beats a note
    n = len(melody)

    def line_of(notes, **kw):                                        # with energy like such notes', that leaks
        return tune(notes, leaky_energy(notes), **kw)

    notes = np.zeros((n, 84))
    notes[np.arange(n), melody - low] = 1.0
    assert clues(notes, notes, 1.0).shape == (n, HIGH - LOW + 1, len(CLUES)) and len(WEIGHTS) == len(CLUES)
    assert np.array_equal(line_of(notes), melody)
    notes[:, 40 - low] = 1.5                                         # a louder bass, out of the tune's range
    assert np.array_equal(line_of(notes), melody)
    one = notes.copy()
    one[20, 72 - low] = 1.1                                          # another note, a little stronger for a beat:
    assert line_of(one, leap=0.0)[20] == 72
    assert np.array_equal(line_of(one, leap=1.0), melody)            # a leap there and back costs more
    # Of two notes as strong, the one that spreads over its neighbours, as a voice's does.
    two = np.zeros((n, 84))
    two[:, [62 - low, 69 - low]] = 1.0
    two[:, [68 - low, 70 - low]] = 0.5
    assert (line_of(two) == 69).all()

    quiet = notes.copy()
    quiet[10:14, LOW - low:HIGH - low + 1] *= 0.5 * CLEAR            # hardly any note: no tune
    line = line_of(quiet)
    assert np.flatnonzero(np.isnan(line)).tolist() == [10, 11, 12, 13]
    assert np.array_equal(line_of(notes[30:50], level=2.5), melody[30:50])   # a stretch, at the song's level

    assert tune_pitch(melody) == 64 and tune_pitch(line, np.arange(n) < 24) == 62
    assert np.isnan(tune_pitch(melody[:MIN_BEATS - 1])) and np.isnan(tune_pitch(np.full(100, np.nan)))
    assert len(line_of(np.zeros((0, 84)))) == 0 and np.isnan(line_of(np.zeros((5, 84)))).all()


def test_lines_other_than_the_tune():
    """The same clues over other ranges: a low voice alone, and the bass under a mix or alone."""
    from hz441.analysis.tune import BASS, BASS_MIX, CLUES, LOW, VOICE, tune

    n, low = 40, 24
    bass = np.repeat([33, 38, 40, 36], 10)
    notes = np.zeros((n, 84))
    for k, strength in enumerate((1.0, 0.6, 0.3)):                                   # with its octave and its fifth
        notes[np.arange(n), bass - low + (0, 12, 19)[k]] = strength

    assert np.array_equal(tune(notes, leaky_energy(notes), reader=BASS), bass)
    mix = notes.copy()
    mix[:, 67 - low] = 2.0                                                           # a louder voice over it
    assert np.array_equal(tune(mix, leaky_energy(mix), reader=BASS_MIX), bass)
    assert (tune(mix, leaky_energy(mix)) == 67).all()
    deep = np.zeros((n, 84))
    deep[:, 47 - low] = 1.0                                                          # B2: under the mix's range
    assert VOICE.low < 47 < LOW and (tune(deep, leaky_energy(deep), reader=VOICE) == 47).all()
    assert all(len(r.weights) == len(CLUES) for r in (VOICE, BASS, BASS_MIX))


def test_pulse_jitter():
    """How far beats fall from where their neighbours say they were due: none for a machine, the spread
    of independent deviations, a slow change of tempo and the odd misplaced beat left out; missing for
    songs with few beats at clear hits."""
    from hz441.analysis.timing import MIN_BEATS, NEAR, deviations, jitter

    rng = np.random.default_rng(1)
    n = 600
    even, hits = 0.5 * np.arange(n), np.ones(n, bool)
    assert jitter(even, hits) < 1e-6                                # a machine
    late = rng.normal(0, 0.010, n)
    assert abs(jitter(even + late, hits) - 10) < 1.2                # 10 ms, whatever the fit takes away
    some = rng.random(n) < 0.7                                      # the same from the clear beats alone
    assert abs(jitter(even + late, some) - 10) < 1.8
    speeding = np.cumsum(0.5 * np.exp(-0.2 * np.arange(n) / n))     # 18 % faster by the end
    assert jitter(speeding, hits) < 0.1
    assert abs(jitter(speeding + late, hits) - jitter(even + late, hits)) < 0.5
    # A beat 30 ms late is read as that, its neighbours hardly moved; a missed beat gives none near it.
    one = even.copy()
    one[300] += 0.030
    d = 1000 * deviations(one, hits)
    assert np.isnan(d[:NEAR]).all() and np.isnan(d[-NEAR:]).all() and np.isfinite(d[NEAR:-NEAR]).all()
    assert np.nanargmax(np.abs(d)) == 300 and 25 < d[300] < 30 and np.abs(np.delete(d, 300)[NEAR:-NEAR]).max() < 5
    gap = np.delete(even, 300)
    d = deviations(gap, hits[1:])
    assert np.isnan(d[300 - NEAR:300 + NEAR]).all() and np.nanmax(np.abs(d)) < 1e-9
    # The lead-in and the end do not count; too few beats, or too few clear ones, give none.
    ragged = even.copy()
    ragged[:400] += rng.normal(0, 0.02, 400)
    assert jitter(ragged, hits, (405, 0)) < 1e-6 and jitter(ragged, hits) > 5
    assert np.isnan(jitter(even[:MIN_BEATS - 1], hits[:MIN_BEATS - 1])) and np.isnan(jitter(even, np.arange(n) % 5 < 2))
    assert np.isnan(jitter(even, np.zeros(0, bool)))                # features without hits


def test_song_map_of_no_songs(tmp_path):
    """A library not analysed yet has no song summaries: the Map's vectors and PCA come out empty,
    without numpy's warnings about empty slices (seen on opening the Statistics panel)."""
    import warnings

    from hz441.analysis.songmap import ITEMS, perspective_matrix, song_map

    project = Project(tmp_path / "data")
    profiles = project.song_profiles(1)
    assert len(profiles) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, columns = perspective_matrix(profiles, list(ITEMS), np.zeros((0, 4)), np.zeros((0, 3)), np.zeros((0, 28)))
        m = song_map(x, profiles.track_ids, columns)
    assert x.shape[0] == 0 and columns and m.coords.shape == (0, 3)


def test_song_map_perspectives(project):
    from hz441.analysis.songmap import (CAP, PRESETS, _standardise, histograms_for, nearest,
                                                perspective_matrix, song_map)

    prof = project.song_profiles()
    ids = prof.track_ids.tolist()
    emb = project.load_embedding("all")
    h = histograms_for(state_histograms_all(emb), emb.track_ids, ids)

    # Every block present gets the same total variance; values capped; no gaps.
    x, cols = perspective_matrix(prof, ("loudness", "brightness", "tempo", "spectrum", "harmony", "states"), h)
    assert len(cols) == x.shape[1] and np.isfinite(x).all()
    for block in (["loudness", "brightness", "tempo"], ["spectrum"], ["harmony"], ["states"]):
        mask = np.array([c.item in block for c in cols])
        assert x[:, mask].var(axis=0).sum() == pytest.approx(1.0)

    # One wild value is capped, a missing one takes the median.
    col = np.r_[np.linspace(90, 110, 98), 1e6, np.nan][:, None]
    z = _standardise(col)
    assert z.max() == CAP and np.isfinite(z).all() and z[-1, 0] == pytest.approx(np.median(z[:-1, 0]), abs=0.05)

    # The map: low and its copy coincide; the strongest column increases along each axis.
    m = song_map(x, ids, cols)
    labels = {project.label(t): ids.index(t) for t in ids}
    assert np.allclose(m.coords[labels["low"]], m.coords[labels["low_copy"]], atol=1e-3)   # FLAC decodes a hair apart
    assert nearest(x, labels["low"], 1)[0][0] == labels["low_copy"]
    assert m.coverage[0] <= m.coverage[1] <= m.coverage[2] <= 1.0 + 1e-9
    for k in range(3):
        if m.explained[k] > 0:
            assert m.corr[np.argmax(np.abs(m.corr[:, k])), k] > 0
            assert m.axis_name(k).startswith(("1st", "2nd", "3rd"))
    arrows = m.arrows(4)
    assert 1 <= len(arrows) <= 4 and len({label for _, label in arrows}) == len(arrows)

    xb, colsb = perspective_matrix(prof, PRESETS["Dynamics"])
    mb = song_map(xb, ids, colsb)
    j = [i for i, c in enumerate(colsb) if c.key == "brightness.median"][0]
    raw = prof.column("brightness.median")          # arrows are real correlations with the axes
    for k in range(2):
        assert mb.corr[j, k] == pytest.approx(np.corrcoef(raw, mb.coords[:, k])[0, 1], abs=1e-6)

    # Two songs, or nothing ticked: still three axes, nothing breaks.
    two = song_map(x[:2], ids[:2], cols)
    assert two.coords.shape == (2, 3) and two.explained[1:].sum() == 0
    none, ncols = perspective_matrix(prof, ())
    assert none.shape == (len(ids), 0) and song_map(none, ids, ncols).coords.shape == (len(ids), 3)


@pytest.mark.slow("four layouts, each fitted twice")
@LAYOUTS
def test_song_layouts_keep_neighbours():
    """M25: the four neighbour layouts of songs give finite maps of the asked dimensions, the same map twice
    with one seed, turned onto the PCA map, and keep more neighbours than it on clustered points; under
    MIN_POINTS points, the PCA map itself."""
    from hz441.analysis.songmap import (MIN_POINTS, SONG_LAYOUTS, align, layout_points, map_quality,
                                        placed_map, song_map)

    rng = np.random.default_rng(1)
    centres = rng.normal(0, 4, (8, 40))            # eight groups in 40 dimensions: two axes cannot part them all
    x = np.vstack([c + rng.normal(0, 1, (25, 40)) for c in centres])
    labels = np.repeat(np.arange(8), 25)
    pca = song_map(x, np.arange(len(x)), [None] * 40).coords
    base = map_quality(x, pca[:, :2])["neighbours"]
    for method in SONG_LAYOUTS:
        for dims in (2, 3):
            y = layout_points(x, method, dims, reference=pca)
            assert y.shape == (len(x), dims) and np.isfinite(y).all()
        y = layout_points(x, method, 2, reference=pca)
        assert np.allclose(y, layout_points(x, method, 2, reference=pca))            # seeded
        for a in range(2):                                                             # turned onto the PCA map
            assert np.corrcoef(y[:, a], pca[:, a])[0, 1] > 0
        q = map_quality(x, y)
        assert q["neighbours"] > base, (method, q, base)
        nn = np.argsort(((y[:, None] - y[None]) ** 2).sum(-1), axis=1)[:, 1:6]
        assert np.mean(labels[nn] == labels[:, None]) > 0.9, method                    # groups stay together
    small = x[:MIN_POINTS - 1]
    ref = song_map(small, np.arange(len(small)), [None] * 40).coords
    assert np.allclose(layout_points(small, "tsne", 2, reference=ref), ref[:, :2])
    tiny = x[::20][:MIN_POINTS]                                                         # the fewest allowed
    assert all(np.isfinite(layout_points(tiny, m, 2)).all() for m in SONG_LAYOUTS)
    # Procrustes: a rotated, reflected, scaled and moved copy comes back exactly.
    theta = 0.7
    r = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ np.diag([1, -1])
    assert np.allclose(align(3 * pca[:, :2] @ r + 5, pca[:, :2]), pca[:, :2])
    # A placed map: correlations of the columns with its coordinates, no variance shares.
    m = placed_map(x, np.arange(len(x)), [None] * 40, layout_points(x, "umap", 2, reference=pca))
    assert m.coords.shape == (len(x), 3) and not m.coords[:, 2].any()
    assert m.corr.shape == (40, 3) and np.abs(m.corr[:, :2]).max() <= 1 + 1e-9 and not m.explained.any()


def state_histograms_all(emb):
    from hz441.analysis import state_histograms
    return state_histograms(emb)


def test_song_groups_and_outlines():
    from types import SimpleNamespace as T

    from hz441.analysis.songmap import group_songs, outline, split_genres

    assert split_genres("Soft Rock; Pop") == ["Soft Rock", "Pop"]
    assert split_genres("Rock/Pop, Jazz") == ["Rock", "Pop", "Jazz"] and split_genres(None) == []
    tracks = {1: T(artist="A", album="X", genre="Rock; Pop", year=1989),
              2: T(artist="A", album="Y", genre="rock", year=1983),
              3: T(artist="B", album="Y", genre=None, year=None),
              4: T(artist=None, album=None, genre="Pop", year=2001)}
    ids = [1, 2, 3, 4]
    assert group_songs("artist", tracks, ids) == {"A": [0, 1], "B": [2], "Unknown artist": [3]}
    assert group_songs("genre", tracks, ids) == {"Rock": [0, 1], "Pop": [0, 3], "No genre": [2]}   # case folded
    assert group_songs("decade", tracks, ids) == {"1980s": [0, 1], "2000s": [3], "No year": [2]}
    assert group_songs("selection", tracks, ids, {"mine": {2, 4}}) == {"mine": [1, 3],
                                                                      "In no other selection": [0, 2]}

    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
    hull = outline(square)
    assert len(hull) == 5 and np.allclose(hull[0], hull[-1]) and [0.5, 0.5] not in hull.tolist()
    line = outline(np.array([[0, 0], [1, 1], [2, 2], [3, 3]]))
    assert line.tolist() in ([[0, 0], [3, 3]], [[3, 3], [0, 0]])                         # collinear → segment
    assert len(outline(np.array([[1, 1], [1, 1]]))) == 0 and len(outline(np.array([[np.nan, 0], [1, 1]]))) == 0


def test_distance_matrix_orders_groups_together():
    from hz441.analysis.songmap import distance_matrix

    rng = np.random.default_rng(3)
    centres = np.array([[0, 0], [10, 0], [0, 10]], float)
    labels = np.array([0, 1, 2] * 6)                      # interleaved on input
    x = centres[labels] + rng.normal(scale=0.3, size=(18, 2))
    d, order = distance_matrix(x)
    assert d.shape == (18, 18) and np.allclose(d, d.T) and np.allclose(np.diag(d), 0)
    assert sorted(order.tolist()) == list(range(18))
    runs = 1 + int(np.sum(np.diff(labels[order]) != 0))
    assert runs == 3                                       # each group in one block
    assert distance_matrix(np.zeros((3, 0)))[0].shape == (3, 3)


def test_state_stretches_and_tours(project):
    from hz441.analysis.states import changes, stretches
    from hz441.gui.state_info import StateInfo

    emb = project.load_embedding("all")
    info = StateInfo(emb)
    tid = int(emb.track_ids[0])
    rows = emb.rows(tid)
    states, times, durations = emb.states[rows], emb.times[rows], emb.durations[rows]
    for s in range(emb.n_states):
        found = stretches(emb, tid, s)
        # the stretches cover exactly the song's segments in that state, in order, without overlap
        covered = sum(int(((times >= a - 1e-6) & (times < b - 1e-6)).sum()) for a, b in found)
        assert covered == int((states == s).sum())
        assert all(a < b for a, b in found) and all(b1 <= a2 for (_, b1), (a2, _) in zip(found, found[1:]))
        tour = info.song_tour(tid, s)
        assert all(t == tid and b - a >= 1.0 for t, a, b in tour) or len(tour) <= 1
        assert [x[1:] for x in tour] == sorted(x[1:] for x in tour)
    # every change from a to b: the a stretch ends where the b stretch starts
    labels = states[np.r_[True, np.diff(states) != 0]]
    a, b = int(labels[0]), int(labels[1])
    found = changes(emb, tid, a, b)
    assert found and all(start < change < end for start, change, end in found)
    for _start, change, _end in found:
        i = int(np.searchsorted(times, change))
        assert states[i] == b and states[i - 1] == a
    windows = info.change_tour(a, b, song=tid)
    song_end = float(times[-1] + durations[-1])
    assert len(windows) == len(found)
    for (_, start, end), (_, change, _) in zip(windows, found):
        # the change is heard with time around it, whatever the length of the stretches
        assert start == pytest.approx(max(0.0, change - 4.0)) and end == pytest.approx(min(song_end, change + 4.0))
    # across songs: at most one excerpt per song, each the song's longest stretch of the state
    s = int(info.order[0])
    tour = info.state_tour(s)
    assert len({t for t, _, _ in tour}) == len(tour) > 0
    for t, start, end in tour:
        assert end - start == pytest.approx(max(y - x for x, y in stretches(emb, t, s)))
    assert info.name(s).startswith(f"{s} · ")
    assert durations.min() > 0


def test_state_names_from_the_space_measures(project):
    from scipy.fft import dct, idct

    from hz441.analysis.state_names import MAJOR, MINOR, nearest_key, state_words
    from hz441.analysis.states import state_shares

    # key profiles: a profile is recognised in any transposition
    assert nearest_key(np.roll(MAJOR, 9))[0] == "A major"
    assert nearest_key(np.roll(MINOR, 4))[0] == "E minor"
    # MFCCs are a cosine transform of the log-mel spectrum: dropping c0 and inverting gives back the
    # envelope's shape (a smooth one, as 19 coefficients keep)
    bands = np.linspace(0, 1, 64)
    envelope = 10 * np.exp(-((bands - 0.2) / 0.1) ** 2) - 5 * bands
    coef = dct(envelope, type=2, norm="ortho")[:20]
    coef[0] = 0
    back = idct(coef, type=2, n=64, norm="ortho")
    assert np.corrcoef(back, envelope - envelope.mean())[0, 1] > 0.99

    emb = project.load_embedding("all")
    names = state_words(project.load_model("all"), emb.state_centers, state_shares(emb))
    assert len(names) == emb.n_states and all(isinstance(n, str) and n for n in names)
    for name in names:
        words = name.split(", ")
        assert len(words) == len(set(words)) <= 3          # no word twice (spectrum and timbre merge)

    # A pitch space: states of the low songs (bass on A) and of the high ones (no bass) say so.
    emb = project.fit("pitch_test", STANDARD_SPACES["pitch"], n_components=6, n_states=4, per_track=100)
    try:
        names = state_words(project.load_model("pitch_test"), emb.state_centers, state_shares(emb))
        reg = emb.scalars[:, SCALARS.index("register")]
        by_state = [np.median(reg[(emb.states == s) & ~emb.silent]) for s in range(emb.n_states)]
        lowest, highest = int(np.nanargmin(by_state)), int(np.nanargmax(by_state))
        assert "low register" in names[lowest] or "bass on A" in names[lowest], names
        assert "high register" in names[highest] or "light bass" in names[highest], names
    finally:
        project.delete_space("pitch_test")


def made_up_song(form: str, bars: int = 8, seed: int = 3, lead: int = 0):
    """One song's beats as a space stores them: bars of 4 with the kick and a chord on the first beat, each
    letter of `form` a section of `bars` bars with its own chords, drums and sound, after `lead` beats."""
    from types import SimpleNamespace

    from hz441.embedding.measures import SCALARS

    rng = np.random.default_rng(seed)
    kinds = {c: k for k, c in enumerate(sorted(set(form)))}
    chords = rng.random((len(kinds), 4, 12)) ** 4
    drums, sound = rng.normal(size=(len(kinds), 23)), rng.normal(size=(len(kinds), len(SCALARS)))
    beats = [(kinds[c], b) for c in form for b in range(4 * bars)]
    if lead:
        beats = [(kinds[form[0]], (-lead + i) % 4) for i in range(lead)] + beats
    n = len(beats)
    kind, at = np.array(beats).T
    classes = chords[kind, (at // 4) % 4] + 0.02 * rng.random((n, 12))
    perc = 0.4 * drums[kind] + 0.05 * rng.normal(size=(n, 23))
    perc[:, :8] = 0.1 + 0.02 * rng.random((n, 8))
    perc[:, 0] += np.array([0.8, 0.2, 0.4, 0.2])[at % 4]
    scal = sound[kind] + 0.1 * rng.normal(size=(n, len(SCALARS)))
    pulse = np.ones(n, bool)
    return SimpleNamespace(track_ids=np.array([1]), offsets=np.array([0, n]), n_segments=n, parts=None,
                           times=np.arange(n) * 0.5, silent=np.zeros(n, bool), pitch_classes=classes,
                           percussive=perc, scalars=scal, rows=lambda t: slice(0, n), on_pulse=lambda sl: pulse[sl])


def test_song_structure(project):
    """Labelled sections: a song made of three distinct sections in the order A B A B C B is read as
    that form, each part from the first beat of a bar, also after a lead-in; short songs are one part."""
    from hz441.analysis.bars import own_bars
    from hz441.analysis.structure import (LETTERS, MIN_BEATS, beat_labels, divide, label_songs, letters,
                                          song_form, song_structure, spaced, track_structure)

    emb = made_up_song("ABABCB")
    s = song_structure(emb, 1)
    assert s.form == "ABABCB" and s.labels == ("A", "B", "C")
    assert [p.start for p in s.parts] == [0, 32, 64, 96, 128, 160] and s.parts[-1].end == emb.n_segments
    assert [p.start for p in s.of("A")] == [0, 64]
    assert song_structure(emb, 1) == s == track_structure(emb, 1)                        # deterministic
    parts, phrases = label_songs(emb)
    assert np.array_equal(parts, beat_labels(s, emb.n_segments))
    # Phrases divide the sections: whole bars, numbered from 0, a new one with every section.
    begin = np.flatnonzero(np.diff(phrases)) + 1
    assert phrases[0] == 0 and set(np.diff(phrases)) <= {0, 1} and not (begin % 4).any()
    assert {p.start for p in s.parts[1:]} <= set(begin.tolist()) and len(begin) > len(s.parts)
    # Without evidence, phrases of 4 bars; with it, where it says; bars that count double, 2 of them.
    assert divide(np.zeros(16)) == [4, 8, 12] and divide(np.zeros(8), double=True) == [2, 4, 6]
    z = np.zeros(11)
    z[[3, 8]] = 4.0
    assert divide(z) == [3, 8] and divide(np.zeros(1)) == divide(np.zeros(0)) == []
    late = song_structure(made_up_song("ABABCB", lead=3), 1)
    assert late.form == "ABABCB" and [p.start for p in late.parts[1:]] == [35, 67, 99, 131, 163]
    assert len(song_structure(made_up_song("A" * 6), 1).labels) <= 2                     # nothing changes
    short = made_up_song("A", bars=MIN_BEATS // 4 - 1)
    assert song_structure(short, 1).form == "A"
    empty = made_up_song("A")
    empty.rows = lambda t: slice(0, 0)
    assert song_structure(empty, 1).parts == ()

    # The likeliest starts first, some bars apart and away from the ends; no more letters than there are.
    p = np.zeros(40)
    p[[1, 10, 12, 20, 39]] = [0.9, 0.5, 0.8, 0.3, 0.9]
    assert spaced(p, 4).tolist() == [12, 20]
    many = np.abs(np.arange(40.0)[:, None] - np.arange(40.0)[None])
    assert len(set(letters(np.stack([many] * 3) * 100, np.zeros(39)))) <= len(LETTERS)

    # Every space has the same form for a song, stored as found; parts follow one another and cover it.
    emb = project.load_embedding("all")
    others = [project.load_embedding(n) for n in project.embeddings() if n != "all"]
    for tid in emb.track_ids:
        st, rows = track_structure(emb, int(tid)), emb.rows(int(tid))
        assert st.parts[0].start == 0 and st.parts[-1].end == rows.stop - rows.start and st.form[0] == "A"
        assert all(a.end == b.start for a, b in zip(st.parts, st.parts[1:]))
        place = own_bars(emb, int(tid)).place
        assert all(place[p.start] == 0 for p in st.parts[1:])
        assert st == song_structure(emb, int(tid)) and np.array_equal(emb.phrases[rows], song_form(emb, int(tid))[1])
        for other in others:
            if int(tid) in other.track_ids and np.array_equal(other.silent, emb.silent):
                assert track_structure(other, int(tid)) == st


def test_fast_structure_matches_librosa():
    """The dense recurrence links the same beats as librosa's, with the same affinities, and the one
    diagonal filter is librosa's of slope 1."""
    import librosa

    from hz441.analysis.structure import PATH_WIDTH, REC_WIDTH, _diagonal_smooth, _recurrence

    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(size=(120, 6)), axis=0)
    ours = _recurrence(x)
    theirs = librosa.segment.recurrence_matrix(x.T, width=REC_WIDTH, mode="affinity", sym=True)
    theirs = theirs.toarray() if hasattr(theirs, "toarray") else theirs
    assert np.array_equal(ours > 0, theirs > 0) and np.abs(ours - theirs).max() < 1e-3
    one = librosa.segment.path_enhance(ours, PATH_WIDTH, n_filters=1, max_ratio=1.0, min_ratio=1.0)
    assert np.allclose(_diagonal_smooth(ours), one, atol=1e-9)


def test_song_forms(project):
    """Every song's parts and form measures are kept with its space; a space fitted before them gets
    them from Update library; the measures read as they should on made-up songs; sections."""
    from hz441.analysis.form import (FORM_MEASURES, form_values, nearest_sections, repetition, song_sections,
                                     sounds_used)
    from hz441.analysis.structure import beat_labels, structure_of, track_structure
    from hz441.project import FORMS_VERSION

    emb = project.load_embedding("all")
    assert emb.parts is not None and emb.parts.shape == (emb.n_segments,)
    assert emb.form is not None and emb.form.shape == (len(emb.track_ids), len(FORM_MEASURES))
    assert project.space_info("all")["forms"] == FORMS_VERSION and not project.spaces_without_forms()
    st = track_structure(emb, int(emb.track_ids[0]))
    assert structure_of(beat_labels(st, sum(p.beats for p in st.parts))) == st
    tid = int(emb.track_ids[0])
    assert np.allclose(form_values(emb, [tid, -5], "sounds"), [emb.form[0, 1], np.nan], equal_nan=True)

    # A space fitted before song forms: Update library adds them, and only them.
    path = project.space_dir() / "all.npz"
    parts, form, coords = emb.parts.copy(), emb.form.copy(), emb.coords.copy()
    emb.parts = emb.form = None
    emb.save(path)
    info = project.space_info("all")
    info.pop("forms")
    (project.space_dir() / "all.json").write_text(__import__("json").dumps(info))
    assert project.spaces_without_forms() == ["all"]
    assert project.update_spaces(only=["all"]) == []          # nothing refitted
    again = project.load_embedding("all")
    assert np.array_equal(again.parts, parts) and np.allclose(again.form, form, equal_nan=True)
    assert np.array_equal(again.coords, coords) and not project.spaces_without_forms()

    # Repetition: a song of one stretch played over and over repeats throughout, and so does A B A B A B;
    # beats that never come back do not; but a sound that drifts slowly counts too (its stretches near in
    # time are near in sound: "comes back" includes "stays"); too short a song has none. Sounds used:
    # one state is 1, four equal ones 4.
    rng = np.random.default_rng(0)
    loop = np.tile(rng.normal(size=(24, 4)), (8, 1)) + 0.01 * rng.normal(size=(192, 4))
    assert repetition(loop) == 1.0
    ab = np.vstack([c + 0.1 * rng.normal(size=(32, 4)) for c in (rng.normal(size=(2, 4)) * 3)[[0, 1, 0, 1, 0, 1]]])
    assert repetition(ab) == 1.0 and repetition(rng.normal(size=(192, 4))) == 0.0
    assert repetition(np.outer(np.arange(192.0), np.ones(4))) == 1.0          # a steady drift
    assert np.isnan(repetition(loop[:20]))
    assert sounds_used(np.array([3, 3, -1, 3])) == 1.0 and abs(sounds_used(np.repeat([0, 1, 2, 3], 5)) - 4) < 1e-9
    assert np.isnan(sounds_used(np.array([-1, -1])))

    # Sections: parts with enough audible beats, inside their song, their role relative to it.
    s = song_sections(again)
    assert len(s) >= len(again.track_ids) - 1
    for k in range(len(s)):
        sl = again.rows(int(s.track_ids[k]))
        assert sl.start <= s.starts[k] < s.ends[k] <= sl.stop and (~again.silent[s.starts[k]:s.ends[k]]).sum() >= 8
    assert np.allclose(s.points(role=True), s.means - s.song_means)
    near = nearest_sections(s, 0, n=3)
    assert 0 not in [j for j, _ in near] and [d for _, d in near] == sorted(d for _, d in near)
    assert song_sections(again, track_ids=[tid]).track_ids.tolist() == [tid] * int((s.track_ids == tid).sum())


def test_recurrence(project, monkeypatch):
    """Recurrence plots and their quantification: loops, held sounds, a random walk and noise read as
    they should; the vectorised line lengths equal a plain loop's; the repeat period and the longest
    return; the windowed measures; songs too short, long ones measured whole; a song and a walk."""
    import hz441.analysis.recurrence as recurrence_module
    from hz441.analysis.recurrence import (MIN_BEATS, THEILER, distances, longest_return, measure, recurrence,
                                           repeat_period, rows_rqa, rqa, song_rqa, windowed)

    def plain(r, lmin=4):                             # RQA with plain loops, for comparison
        n = len(r)
        on, vert, lines = np.zeros((n, n), bool), np.zeros((n, n), bool), []
        for k in range(1, n):
            run = 0
            for i in range(n - k + 1):
                if i < n - k and r[i, i + k]:
                    run += 1
                    continue
                if run >= lmin:
                    lines.append(run)
                    on[np.arange(i - run, i), np.arange(i - run, i) + k] = True
                run = 0
        for j in range(n):
            run = 0
            for i in range(n + 1):
                if i < n and r[i, j]:
                    run += 1
                    continue
                if run >= lmin:
                    vert[i - run:i, j] = True
                run = 0
        up = r.sum() / 2
        return [((on & ~(vert | vert.T)).sum()) / up, vert.sum() / r.sum(), np.mean(lines) if lines else 0.0,
                on.sum() / up]

    rng = np.random.default_rng(0)
    for seed in range(4):
        x = rng.normal(size=(80, 3)) if seed % 2 else np.cumsum(rng.normal(size=(80, 3)), axis=0)
        r, _ = recurrence(x, rate=0.15)
        m = rqa(r)
        assert np.allclose([m.rep, m.lam, m.length, m.det], plain(r))

    # A loop: repeats, no stays. Held sounds (at a fixed threshold): stays and DET, but no repeats. A random
    # walk: stays (a slow drift), no repeats. Noise: nothing.
    loop = np.tile(rng.normal(size=(16, 4)), (20, 1)) + 0.05 * rng.normal(size=(320, 4))
    r, eps = recurrence(loop)
    n = len(r)
    assert r.dtype == bool and np.array_equal(r, r.T) and eps > 0
    assert abs(r.sum() / (n * n - n - 2 * sum(n - k for k in range(1, THEILER))) - 0.05) < 0.005
    assert not any(np.diagonal(r, k).any() for k in range(THEILER))          # the Theiler band is empty
    m = rqa(r)
    assert m.rep > 0.7 and m.det > 0.7 and m.lam < 0.05 and m.length > 4
    held = np.repeat(rng.normal(size=(5, 4)) * 3, 64, axis=0) + 0.05 * rng.normal(size=(320, 4))
    fixed = distances(held) <= 1.0
    for k in range(THEILER):
        fixed[np.arange(n - k), np.arange(k, n)] = fixed[np.arange(k, n), np.arange(n - k)] = False
    m = rqa(fixed)
    assert m.lam > 0.9 and m.det > 0.9 and m.rep < 0.01
    walk = measure(np.cumsum(rng.normal(size=(320, 4)), axis=0)).measures
    assert walk.lam > 0.5 and walk.rep < 0.1
    noise = measure(rng.normal(size=(320, 4))).measures
    assert max(noise.rep, noise.lam, noise.det) < 0.05
    assert rqa(np.zeros((70, 70), bool)).rep == 0                         # no recurrences: no measures

    # The repeat period: a drifting loop of 8 or 16 beats (its near copies nearest, as in music); the longest
    # return is counted up to its lag, so a vamp's line overlapping its own copy is not one long return.
    for p in (8, 16):
        for seed in range(5):
            g = np.random.default_rng(seed)
            x = (np.tile(g.normal(size=(p, 4)), (320 // p + 1, 1))[:320] + 0.05 * g.normal(size=(320, 4))
                 + np.cumsum(0.05 * g.normal(size=(320, 4)), axis=0))
            rec = measure(x)
            assert rec.period == p
            ret = rec.longest
            assert ret is not None and 0 < ret.beats <= ret.lag and ret.first < ret.second < 320
            assert longest_return(recurrence(x)[0]) == ret
    assert repeat_period(np.zeros((30, 30), bool)) is None and longest_return(np.zeros((70, 70), bool)) is None

    # Windowed REP and LAM: one value a beat, in 0–1; the loop's windows repeat throughout.
    rep, lam = windowed(r)
    assert rep.shape == lam.shape == (n,) and 0 <= rep.min() and rep.max() <= 1 and 0 <= lam.min() <= lam.max() <= 1
    assert rep.min() > 0.3
    assert np.isnan(windowed(r[:40, :40])[0]).all()

    # Too short a song is not measured; a long one is, whole.
    assert measure(loop[:MIN_BEATS - 1]) is None and measure(loop[:MIN_BEATS]) is not None
    long = measure(np.tile(rng.normal(size=(32, 6)), (94, 1))[:3000] + 0.1 * rng.normal(size=(3000, 6)))
    assert long.matrix.shape == (3000, 3000) and long.period == 32

    # A song of the library, over its audible beats; a walk's rows in play order, silent ones left out.
    emb = project.load_embedding("all")
    tid = max(emb.track_ids, key=lambda t: emb.rows(int(t)).stop - emb.rows(int(t)).start)
    sl = emb.rows(int(tid))
    audible = np.arange(sl.start, sl.stop)[~emb.silent[sl]]
    assert len(audible) < MIN_BEATS and song_rqa(emb, int(tid)) is None          # the test songs are short
    monkeypatch.setattr(recurrence_module, "MIN_BEATS", 16)
    rec = song_rqa(emb, int(tid))
    assert np.array_equal(rec.rows, audible) and rec.matrix.shape == (len(audible),) * 2
    assert 0 <= rec.measures.rep <= rec.measures.det <= 1 and 0 <= rec.measures.lam <= 1
    monkeypatch.undo()
    rows = np.concatenate([np.arange(sl.start, sl.stop)] * 3)
    walked = rows_rqa(emb, rows)
    assert walked is not None and len(walked.rows) == 3 * len(audible)
    assert walked.measures.det > 0.5                  # played three times: its returns are copies


def test_stretch(project):
    """Stretching keeps the pitch and gives exact lengths; the shadow's Stretch fit fills every block
    with one passage; stretched walks keep a common beat."""
    from hz441.audition import SR
    from hz441.shadow import (MAX_STRETCH, Piece, ShadowMatcher, ShadowOptions, piece_audio,
                                      render_shadow, stretch)
    from hz441.walk import Walker, WalkOptions, fold

    # A 440 Hz tone, 1.5 times longer: same pitch, exact length.
    t = np.arange(SR) / SR
    tone = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1).astype(np.float32)
    y = stretch(tone, int(1.5 * SR))
    assert y.shape == (int(1.5 * SR), 2) and np.isfinite(y).all()
    spec = np.abs(np.fft.rfft(y[SR // 4:SR, 0]))
    assert abs(np.argmax(spec) * SR / (3 * SR // 4) - 440) < 5

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    tracks = project.tracks()
    paths = {t: tracks[t].path for t in tracks}
    path = tracks[ids["low"]].path
    # A stretched piece plays its length (margins included), where it is placed.
    p = Piece(at=10.0, length=2.0, track_id=ids["low"], start=4.0, gain_db=0.0, distance=0.0, source_length=1.4)
    # Its crossfade is over at the cut, where its first beat starts; a long one is centred just before it.
    start, x = piece_audio(p, path, 0.04)
    assert abs(len(x) - round(2.04 * SR)) <= 1 and start == round(9.96 * SR)
    assert piece_audio(p, path, 0.5)[0] == round((10.0 - 0.25 - 0.02) * SR)
    plain = piece_audio(Piece(10.0, 2.0, ids["low"], 4.0, 0.0, 0.0), path, 0.04)[1]
    assert abs(len(plain) - len(x)) <= 1

    # Shadow, Stretch: one passage per block (no fills), each stretched within the limits.
    plan = ShadowMatcher(emb, tracks).plan(ids["mixed"], ShadowOptions(every=4, fit="stretch", look_back=0))
    assert plan.pieces and not any(q.fill for q in plan.pieces)
    stretched = [q for q in plan.pieces if q.source_length > 0]
    assert stretched and all(1 / MAX_STRETCH <= q.source_length / q.length <= MAX_STRETCH for q in stretched)
    audio = render_shadow(plan, paths, (0.0, 8.0))
    assert audio.shape == (8 * SR, 2) and np.isfinite(audio).all() and np.abs(audio).max() > 0.01

    # Walks, Stretch: every piece's beats at the common beat (folded by factors of 2).
    assert fold(1.0) == 1.0 and fold(2.0) == 1.0 and abs(fold(1.6) - 0.8) < 1e-12 and fold(0.3) == 0.3 * 4
    low = emb.rows(ids["low"])
    beat = 0.5
    walk = Walker(emb, tracks, project.walk_blocks(emb)).walk(low.start, WalkOptions(tempo="stretch", beat=beat, no_repeat=2), seconds=12.0)
    for q in walk.pieces:
        per_beat = q.length / q.beats
        assert 2 ** -0.5 - 1e-9 <= per_beat / beat <= 2 ** 0.5 + 1e-9
        assert abs(np.log2(per_beat / beat) - round(np.log2(per_beat / beat))) < 2e-3   # a power of 2 of it (within 0.1 %: left as it is)
    t = 0.0
    for q in walk.pieces:
        assert abs(q.at - t) < 1e-6
        t += q.length
    end = walk.pieces[-1].at + walk.pieces[-1].length
    audio = render_shadow(walk, paths, (0.0, end))
    assert abs(len(audio) / SR - end) < 0.01 and np.isfinite(audio).all()


def test_song_portraits(project):
    """Portraits: angles that cover the song in order, channels scaled to the space (a louder beat draws
    thicker, unclear keys grey), smooth portraits smoother than hairy ones, the parts' runs, a beat
    found by its angle; repeat chords at a loop's period, longest first."""
    from types import SimpleNamespace

    from hz441.analysis import portrait as P

    emb = project.load_embedding("all")
    sc = P.scales(emb)
    assert all(sc.low[m] < sc.high[m] for m in P.SCALED)
    tid = int(emb.track_ids[0])
    p = P.song_portrait(emb, tid, sc)
    n = len(p.start)
    assert n == len(emb.track_times(tid)) and p.start[0] == 0 and np.isclose(p.end[-1], 2 * np.pi)
    assert (np.diff(p.start) > 0).all() and (p.end > p.start).all()
    assert ((p.radius >= P.RADIUS_IN) & (p.radius <= P.RADIUS_IN + P.RADIUS_SPAN)).all()
    assert (p.radius + p.half <= P.OUTER + 1e-9).all()      # inside the rim
    loud = p.values["loudness"]
    ok = p.audible & np.isfinite(loud)
    hi, lo = np.argmax(np.where(ok, loud, -np.inf)), np.argmin(np.where(ok, loud, np.inf))
    assert p.half[hi] > p.half[lo]
    assert np.allclose(p.saturation, P.SATURATION[0] + P.SATURATION[1] * p.clarity)
    assert ((p.hue >= 0) & (p.hue < 1)).all()
    smooth = P.song_portrait(emb, tid, sc, smooth=True)
    assert np.abs(np.diff(smooth.radius)).mean() <= np.abs(np.diff(p.radius)).mean()
    assert p.parts and p.parts[0][0] == 0 and p.parts[-1][1] == n
    assert all(a < b for a, b, _ in p.parts) and all(p.parts[i][1] == p.parts[i + 1][0] for i in range(len(p.parts) - 1))
    assert p.phrases[0][0] == 0 and p.phrases[-1][1] == n and all(x[1] == y[0] for x, y in zip(p.phrases, p.phrases[1:]))
    assert all(p.parts[k][0] <= a < b <= p.parts[k][1] for a, b, k in p.phrases)       # each within its part
    b = n // 2
    assert p.beat_at((p.start[b] + p.end[b]) / 2) == b
    assert np.isclose(p.angle(p.times[b]), p.start[b])
    # Repeat chords: a 16-beat pattern played eight times (a loop), in a stand-in for a space.
    rng = np.random.default_rng(0)
    x = np.tile(rng.standard_normal((16, 4)), (8, 1)) + 0.01 * rng.standard_normal((128, 4))
    stub = SimpleNamespace(coords=x.astype(np.float32), silent=np.zeros(128, bool),
                           rows=lambda _t: slice(0, 128))
    chords = P.repeat_chords(stub, 0)
    assert chords and len(chords) <= P.MAX_CHORDS
    assert [c.beats for c in chords] == sorted((c.beats for c in chords), reverse=True)
    assert all(c.beats >= P.CHORD_BEATS and (c.second - c.first) % 16 == 0 for c in chords)
    assert P.repeat_chords(stub, 0, min_beats=200) == []
    # Merged into bands: the loop's overlapping runs become fewer bands, none overlapping another.
    bands = P.merge_chords(chords)
    assert 0 < len(bands) <= len(chords)
    assert all(b.a0 < b.a1 <= b.b0 < b.b1 for b in bands)
    for i, x in enumerate(bands):
        for y in bands[i + 1:]:
            assert not (x.a0 < y.a1 and y.a0 < x.a1 and x.b0 < y.b1 and y.b0 < x.b1)
    C = P.Chord
    assert P.merge_chords([C(0, 20, 8), C(4, 24, 8), C(40, 60, 8)]) == [P.ChordBand(0, 12, 20, 32),
                                                                        P.ChordBand(40, 48, 60, 68)]
    assert P.merge_chords([C(0, 10, 8), C(6, 14, 8)]) == [P.ChordBand(0, 10, 10, 22)]   # cut at the return
    assert P.merge_chords([]) == []


def test_chords():
    """Chords found as the options say: M29's rule reproduced; held passages found by dropping only
    stays; one-beat gaps bridged; each repeat joined to the next; shuffled beats give none; the options
    kept in range."""
    from types import SimpleNamespace

    from hz441.analysis import chords as C
    from hz441.analysis import portrait as P
    from hz441.analysis import recurrence as R

    rng = np.random.default_rng(0)

    def plot(x, eps=0.2):                                   # recurrence at a fixed threshold, the band empty
        d = R.distances(x)
        n = len(d)
        far = np.abs(np.subtract.outer(np.arange(n), np.arange(n))) >= R.THEILER
        return (d <= eps) & far

    # M29's rule: a loop of 16 beats, 8 copies, as `portrait.repeat_chords` finds it.
    x = (np.tile(rng.standard_normal((16, 4)), (8, 1)) + 0.01 * rng.standard_normal((128, 4))).astype(np.float32)
    stub = SimpleNamespace(coords=x, silent=np.zeros(128, bool), rows=lambda _t: slice(0, 128))
    old = P.repeat_chords(stub, 0)
    r, _ = R.recurrence(x)
    assert old and C.repeats(r, C.LEGACY, split=False)[:P.MAX_CHORDS] == old
    d = R.distances(x)
    kept = d.copy()
    assert (R.threshold(d)[0] == r).all() and np.array_equal(d, kept)       # the distances untouched

    # Held passages: each copy holds one sound for 10 beats, then 6 others. Dropping blocks loses the
    # loop; dropping only stays (a sound held on) keeps it, each copy joined to the next.
    held = rng.standard_normal(4)
    copy = np.vstack([np.tile(held, (10, 1)), rng.standard_normal((6, 4))])
    x = np.tile(copy, (8, 1)) + 0.005 * rng.standard_normal((128, 4))
    r = plot(x)
    st = C.stays(r)
    assert st[0, 5] and st[5, 0] and not st[0, 16] and not st[0, 20]       # within a copy's held sound only
    opts = C.ChordOptions(gap=0)
    by_blocks = C.repeats(r, dataclasses.replace(opts, held="blocks"))
    by_stays = C.repeats(r, opts)
    assert not [c for c in by_blocks if c.second - c.first == 16]
    chain = {(c.first, c.second) for c in by_stays if c.second - c.first == 16 and c.beats == 16}
    assert {(16 * m, 16 * (m + 1)) for m in range(7)} <= chain
    assert C.repeats(r, dataclasses.replace(opts, held="keep"))                         # stays too: short lags inside a copy
    assert any(c.second - c.first < 10 for c in C.repeats(r, dataclasses.replace(opts, held="keep", shortest=4)))

    # One beat changed in every copy (at a different place): bridged with gap 1, broken without.
    pattern = rng.standard_normal((16, 4))
    x = np.tile(pattern, (8, 1)) + 0.005 * rng.standard_normal((128, 4))
    for m in range(8):
        x[16 * m + (3 * m) % 16] = rng.standard_normal(4) * 3
    r = plot(x)
    lag16 = lambda cs: max((c.beats for c in cs if c.second - c.first == 16), default=0)   # noqa: E731
    assert lag16(C.repeats(r, C.ChordOptions(gap=0))) < 16 <= lag16(C.repeats(r, C.ChordOptions(gap=1)))
    s = np.array([[1], [0], [1], [0], [0], [1], [0]], bool)
    assert C.bridge(s, 1)[:, 0].tolist() == [1, 1, 1, 0, 0, 1, 0]
    assert C.bridge(s, 2)[:, 0].tolist() == [1, 1, 1, 1, 1, 1, 0]

    # Each repeat to the next: only one lag (here the period, 16) apart.
    nxt = C.repeats(r, C.ChordOptions(show="next"), period=16)
    assert nxt and all(abs(c.second - c.first - 16) <= 1 for c in nxt)
    assert C.repeats(r, C.ChordOptions(show="next")) == []                  # no period, no lag
    assert all(c.second - c.first == 32 for c in C.repeats(r, C.ChordOptions(show="next", lag=32, tolerance=0)))

    # Found in a song: merged, capped, its coverage; nothing for shuffled beats at the defaults.
    sd = C.SongDistances(rows=np.arange(128), start=0, beats=128, d=R.distances(x))
    found = C.find(sd, C.ChordOptions(rate=0.10))
    assert found.bands and found.repeats >= len(found.bands) and 0 < found.coverage <= 1
    assert len(C.find(sd, C.ChordOptions(rate=0.10, most=5)).bands) <= 5
    assert C.find(sd, C.ChordOptions(show="off")).bands == [] and C.find(None, C.ChordOptions()).bands == []
    noise = rng.standard_normal((400, 6)).astype(np.float32)
    shuffled = C.SongDistances(rows=np.arange(400), start=0, beats=400, d=R.distances(noise))
    assert C.find(shuffled, C.ChordOptions()).coverage < 0.05

    # Options: in range, the changed ones named.
    v = C.ChordOptions(show="bad", rate=0.9, gap=9, lag=2, most=1, opacity=0.0).valid()
    assert (v.show, v.rate, v.gap, v.lag, v.most, v.opacity) == ("all", 0.20, 4, 4, 5, 0.2)
    assert C.ChordOptions(gap=2, lighten=0.0).changed() == {"gap": 2, "lighten": 0.0}
    assert C.ChordOptions(lighten=0.0).detection() == C.ChordOptions()


def test_rhythm_wheels(project):
    """Rhythm wheels: the hit at a beat's first place; a groove that comes
    round every 3 beats folds on 3, the beat where the harmony changes at twelve o'clock, and `turn` moves it; louder
    drums are stronger; the signature's points where the hits are; rings from the centre outwards; a
    beat found by its angle and ring; and a real space's wheel."""
    from types import SimpleNamespace

    from hz441.analysis import rhythm_wheel as W
    from hz441.embedding.measures import PERCUSSIVE_COLUMNS

    n = 121
    g = np.full((n, W.STEPS), 0.2)
    g[:, 0] = 3.0                                       # the beat's hit
    g[2::3, 0] = 6.0                                    # … strongest on beats 2, 5, 8 …
    g[0::3, 4] = 4.0                                    # an off-beat in every third beat
    g /= g.mean(axis=1, keepdims=True)
    perc = np.zeros((n, PERCUSSIVE_COLUMNS), np.float32)
    perc[:, W.GROOVE] = g
    perc[:, W.LOUDNESS] = -20.0
    perc[60:, W.LOUDNESS] = -10.0                       # louder drums in the second half
    chords = np.eye(12)[(np.arange(n) + 1) // 3 % 12]    # a new chord on beats 2, 5, 8 …
    stub = SimpleNamespace(percussive=perc, pitch_classes=chords, silent=np.zeros(n, bool), times=np.arange(n) * 0.5,
                           durations=np.full(n, 0.5), parts=None, rows=lambda _t: slice(0, n),
                           on_pulse=lambda _s: np.ones(n, bool))
    sc = W.rhythm_scales(stub)
    w = W.rhythm_wheel(stub, 7, sc)
    assert w.auto_group and w.pattern.found and w.group == 3 and w.phase == 2 and w.turn == 0
    assert w.strength[70, 0] > w.strength[10, 0]        # louder drums, stronger
    assert np.isclose(w.tempo, 120.0) and w.steadiness > 0.9 and w.level > 0
    peaks = set(np.flatnonzero(w.signature > W.PEAK_OVER * w.signature.mean()).tolist())
    assert {0, 8, 16} <= peaks                           # the beats' hits …
    assert (8 * ((0 - w.phase) % 3) + 4) in peaks        # … and the off-beat
    assert w.place[w.phase] == 0 and w.ring[0] == 0 and w.ring[w.phase] == 1 and w.rings == w.ring.max() + 1
    assert (np.diff(w.ring) >= 0).all()
    assert w.bars.found and w.sure > 0.9 and np.array_equal(w.count, w.ring * 3 + w.place)
    turned = W.rhythm_wheel(stub, 7, sc, turn=1)
    assert turned.phase == 0 and turned.turn == 1
    five = W.rhythm_wheel(stub, 7, sc, group=5)
    assert five.group == 5 and len(five.signature) == 40 and five.place.max() == 4 and five.pattern.group == 3
    four = W.rhythm_wheel(stub, 7, sc, group=4)
    assert four.group == 4 and not four.auto_group and len(four.signature) == 32
    b = 40
    a0, a1 = w.angles(b, 3)
    r0, r1 = w.radii(int(w.ring[b]))
    assert w.beat_at((a0 + a1) / 2, (r0 + r1) / 2) == b
    top = int(w.group * 5 + w.phase)                     # a beat at twelve o'clock: its hit centred there
    assert w.place[top] == 0 and np.isclose(sum(w.angles(top, 0)), 0) and w.angles(top, 0)[0] < 0
    mid = sum(w.radii(int(w.ring[top]))) / 2
    assert w.beat_at(-0.01, mid) == w.beat_at(0.01, mid) == top
    assert w.beat_of(w.times[b] + 0.1) == b and np.isclose(w.hand(w.times[b]), 2 * np.pi * w.place[b] / 3)
    # Beats carried on through a held ending are drawn, but do not count in the signature.
    perc[90:, W.GROOVE] = np.roll(perc[90:, W.GROOVE], 2, axis=1)
    stub.on_pulse = lambda _s: np.arange(n) < 90
    ended = W.rhythm_wheel(stub, 7, sc)
    assert ended.group == 3 and ended.phase == w.phase and len(ended.ring) == n and ended.strength[100].max() > 0
    stub.on_pulse = lambda _s: np.ones(n, bool)
    assert ended.steadiness > 0.9 and not np.allclose(ended.signature, W.rhythm_wheel(stub, 7, sc).signature)
    # A real space.
    emb = project.load_embedding("all")
    rs = W.rhythm_scales(emb)
    assert rs is not None and rs.loud_low < rs.loud_high and rs.groove_high > 0
    real = W.rhythm_wheel(emb, int(emb.track_ids[0]), rs)
    assert real.group in W.GROUPS and real.strength.shape == (len(real.times), W.STEPS)
    assert ((real.strength >= 0) & (real.strength <= 1)).all()
    assert W.rhythm_scales(SimpleNamespace(percussive=None)) is None


def test_bars(project):
    """Where bars start: the beat where the harmony changes and the loudness steps, in groups of 3, 4, 5 and 7;
    a short bar in the middle shifts the rest and skips places in the count; the lead-in and the ending are
    counted on; a song with nothing to find, or without a pulse, is not found; a real space."""
    from types import SimpleNamespace

    from hz441.analysis import bars as Q
    from hz441.embedding.measures import PERCUSSIVE_COLUMNS

    rng = np.random.default_rng(2)
    n = 240

    def song(first, clear=True):
        """A song whose bars start at the beats `first`."""
        starts = np.isin(np.arange(n), first)
        perc = rng.normal(0, 0.1, (n, PERCUSSIVE_COLUMNS))
        chords = np.eye(12)[(np.cumsum(starts) * 5) % 12] + 0.05 * rng.random((n, 12))
        return SimpleNamespace(percussive=perc, pitch_classes=chords if clear else rng.random((n, 12)),
                               rows=lambda _t: slice(0, n),
                               on_pulse=lambda _s: (np.arange(n) >= 6) & (np.arange(n) < 230))

    for group in (3, 4, 5, 7):
        first = np.arange(2, n, group)
        got = Q.song_bars(song(first), 0, group)
        assert got.group == group and got.found and np.array_equal(np.flatnonzero(got.place == 0), first)
        assert (np.diff(got.count) == 1).all()
        assert (got.sure[:6] == 0).all() and (got.sure[230:] == 0).all() and got.sure[6:230].min() > 1 / group
    # One bar of 2 beats among fours: the bars after it start where they should.
    odd = np.r_[np.arange(0, 120, 4), np.arange(122, n, 4)]
    got = Q.song_bars(song(odd), 0, 4)
    assert np.mean(np.isin(np.flatnonzero(got.place == 0), odd)) > 0.95 and got.place[200] == (200 - 122) % 4
    step = np.diff(got.count)
    assert (step >= 1).all() and (step > 1).sum() == 1 and step.max() == 3
    # Nothing to find.
    assert not Q.song_bars(song(odd, clear=False), 0, 4).found
    still = song(odd)
    still.on_pulse = lambda _s: np.zeros(n, bool)
    none = Q.song_bars(still, 0, 4)
    assert not none.found and none.sure.max() == 0 and np.array_equal(none.count, np.arange(n))
    assert Q.as_count(np.array([3, 0, 1, 0, 1, 2]), 4).tolist() == [3, 4, 5, 8, 9, 10]
    assert Q.change(np.eye(3)[[0, 0, 1, 1]], 1).round(6).tolist() == [0, 0, 1, 0]
    # A real space.
    emb = project.load_embedding("all")
    for i, tid in enumerate(int(t) for t in emb.track_ids):
        b, sl = Q.song_bars(emb, tid, 3 + i % 2), emb.rows(tid)
        assert len(b.count) == sl.stop - sl.start and b.group == 3 + i % 2 and b.place.max() < b.group
        assert ((b.sure >= 0) & (b.sure <= 1)).all() and (np.diff(b.count) >= 1).all()


def test_beat_patterns():
    """The beats a rhythm takes to come round: cycles of 3, 4, 5 and 7 beats among random differences; twice 7
    where the beats alternate at double speed; 4, not found, for a rhythm without a cycle, one beat alike, a
    song too short or one whose beats do not count; the likeness highest at the cycle."""
    from hz441.analysis.pattern import LAGS, USUAL, beat_pattern, likeness

    rng = np.random.default_rng(4)
    n = 400

    def song(cycle, noise=1.0):
        bars = rng.normal(size=(cycle, 8))
        return np.abs(1 + 0.5 * (bars[np.arange(n) % cycle] + noise * rng.normal(size=(n, 8))))

    every = np.ones(n, bool)
    for cycle in (3, 4, 5, 7):
        g = song(cycle)
        got = beat_pattern(g, every)
        assert got.group == cycle and got.found and got.likeness.shape == (LAGS,)
        assert (int(np.argmax(got.likeness)) + 1) % cycle == 0
    # A cycle of 7 whose beats are tracked twice as fast: strong and weak beats alternate, and only 14 beats on
    # does everything come round.
    pattern = np.tile(np.array([[2.0] + [0.2] * 7, [0.2] * 4 + [1.0] + [0.2] * 3]), (7, 1))
    pattern[[2, 6, 8], 2] += 1.2
    g = np.abs(pattern[np.arange(n) % 14] + 0.2 * rng.normal(size=(n, 8)))
    assert beat_pattern(g, every).group == 14
    # Nothing to find.
    random = beat_pattern(rng.random((n, 8)), every)
    assert random.group == USUAL == 4
    same = beat_pattern(np.ones((n, 8)), every)
    assert same.group == 4 and not same.found
    short = beat_pattern(song(3)[:30], every[:30])
    assert short.group == 4 and not short.found and np.isnan(short.likeness).all()
    assert not beat_pattern(song(3), np.zeros(n, bool)).found
    # Beats that do not count are left out: noise in half the song changes nothing where the rest is clear.
    g = song(5, noise=0.3)
    g[200:] = 50 * rng.random((200, 8))
    assert beat_pattern(g, np.arange(n) < 200).group == 5
    whole, parts = likeness(song(3), every)
    assert whole.shape == (LAGS + 3,) and np.isnan(whole[0]) and parts.shape == (8, LAGS + 3)


def test_state_colors(project):
    """The states' palettes: distinct as before (golden-angle hues); by sound, near states near colours;
    CIELAB both ways; the order by sound a permutation along a shorter path than the states' numbers;
    distinct without centres."""
    from PySide6.QtGui import QColor

    from hz441.analysis import state_colors as SC

    old = np.array([QColor.fromHslF((i * 0.618034) % 1.0, 0.75, 0.62 if i % 2 == 0 else 0.48).getRgbF()[:3]
                    for i in range(20)])
    assert np.allclose(SC.distinct(20), old, atol=1e-3) and SC.distinct(0).shape == (0, 3)
    centres = np.vstack([np.zeros(6), np.full(6, 0.05), np.full(6, 5.0), np.r_[5.0, -5, 0, 0, 0, 0]])
    pal = SC.by_sound(centres)
    assert pal.shape == (4, 3) and ((pal >= 0) & (pal <= 1)).all()
    assert np.linalg.norm(pal[0] - pal[1]) < np.linalg.norm(pal[0] - pal[2])
    lab = np.array([[50.0, 20, -30], [70, -10, 40]])
    assert np.allclose(SC.rgb_to_lab(SC.lab_to_rgb(lab)), lab, atol=0.05)
    assert np.allclose(SC.palette("sound", None, 5), SC.distinct(5))
    assert np.allclose(SC.palette("distinct", centres, 4), SC.distinct(4))

    emb = project.load_embedding("all")
    order = SC.sound_order(emb.state_centers)
    assert sorted(order) == list(range(emb.n_states))
    lab = SC.rgb_to_lab(SC.by_sound(emb.state_centers))

    def length(o):
        return np.linalg.norm(np.diff(lab[o], axis=0), axis=1).sum()
    assert length(order) < length(np.arange(emb.n_states))
    assert len(SC.sound_order(centres[:2])) == 2


def test_tapestries(project):
    """Tapestries: by parts, each part starts a new row with its first beat at its place in the group;
    in sequence beat b at row ⌊b/w⌋, column b mod w; a repeated pattern recurs in every row; the song's
    scale spans 0–1; the suggested lengths; a real space."""
    from types import SimpleNamespace

    from hz441.analysis import tapestry as T

    parts = np.array([0] * 10 + [1] * 7 + [0] * 11)
    lay = T.by_parts(len(parts), parts, group=4, count=np.arange(28) + 3, bars=1)
    assert lay.width == 4 and lay.by_parts and [m[1] for m in lay.margins] == [0, 1, 0]
    assert lay.col[1] == 0 and lay.col[0] == 3                # beat 1 starts a bar
    for a in (0, 10, 17):                                     # each part on a new row
        assert lay.row[a] > lay.row[a - 1] if a else lay.row[a] == 0
        assert lay.col[a] == (a - 1) % 4
    assert (np.diff(lay.row) >= 0).all() and lay.rows == lay.row.max() + 1
    assert lay.beat_at(int(lay.row[12]), int(lay.col[12])) == 12
    short = T.by_parts(8, None, group=4, count=np.array([0, 1, 2, 3, 4, 5, 8, 9]), bars=1)   # a bar of 2 beats
    assert short.row.tolist() == [0, 0, 0, 0, 1, 1, 2, 2] and short.col.tolist() == [0, 1, 2, 3, 0, 1, 0, 1]
    wide = T.by_parts(400, None, group=4, count=np.arange(400))            # Auto: about square
    assert wide.width == 4 * T.auto_bars(400, 4) == 20 and wide.rows == 20

    seq = T.sequential(50, 16)
    assert not seq.by_parts and seq.rows == 4 and seq.row[33] == 2 and seq.col[33] == 1
    assert T.sequential(10, 1000).width == T.MAX_WIDTH

    states = np.tile([3, 1, 4, 1], 30)
    assert T.recurring_rows(states, None, 4, np.arange(120)) == 1.0
    rng = np.random.default_rng(0)
    assert T.recurring_rows(rng.integers(0, 64, 120), None, 4, np.arange(120)) < 0.2
    assert np.isnan(T.recurring_rows(states[:4], None, 4, np.arange(4)))

    v = np.linspace(-30, -10, 101)
    u = T.unit(v, np.ones(101, bool))
    assert np.isclose(u.min(), 0) and np.isclose(u.max(), 1) and u[50] == pytest.approx(0.5)
    assert np.allclose(T.unit(v, np.ones(101, bool), (-50.0, 0.0)), (v + 50) / 50)

    assert T.suggested_lengths(4, 6) == [4, 6, 8, 16, 32] and T.suggested_lengths(3, 12) == [3, 6, 12, 24]
    assert set(T.value_measures()) >= set(SCALARS) | {"clarity", "speed"} and T.is_category("key")

    emb = project.load_embedding("all")
    tid = int(emb.track_ids[0])
    n = emb.rows(tid).stop - emb.rows(tid).start
    for key in list(T.CATEGORIES) + list(T.value_measures()):
        raw = T.raw_values(emb, tid, key)
        assert raw.shape == (n,), key
    assert (T.raw_values(emb, tid, "state") >= 0).any()
    speed = T.raw_values(emb, tid, "speed")
    assert (speed >= 0).all() and speed[0] == speed[1]
    lo, hi = T.space_scale(emb, "loudness")
    assert lo < hi and T.space_scale(emb, "speed")[1] > 0
    assert "sound" not in T.CATEGORIES                  # the states' palette is chosen for every view
    assert T.raw_values(SimpleNamespace(rows=lambda _t: slice(0, 3), parts=None), 0, "part").tolist() == [-1] * 3


def test_key_paths(project):
    """Key paths: a C major song points at C, A minor too, G major at G; a single note reaches the
    rim and a diatonic scale 0.53; smoothing shortens the steps; the measures; a real space."""
    from types import SimpleNamespace

    from hz441.analysis import key_path as P

    def stub(classes, silent=None):
        n = len(classes)
        return SimpleNamespace(pitch_classes=np.asarray(classes, float), times=np.arange(n) * 0.5,
                               durations=np.full(n, 0.5), parts=np.zeros(n, np.int8),
                               silent=np.zeros(n, bool) if silent is None else silent,
                               rows=lambda _t: slice(0, n))

    def scale(*notes):
        v = np.zeros(12)
        v[list(notes)] = 1.0 / len(notes)
        return v

    c_major = scale(0, 2, 4, 5, 7, 9, 11)
    g_major = scale(7, 9, 11, 0, 2, 4, 6)
    path = P.key_path(stub(np.tile(c_major, (40, 1))), 1)
    assert path.valid.all() and (path.places() == 0).all()
    assert np.allclose(np.abs(path.z), P.DIATONIC, atol=1e-9) and P.DIATONIC == pytest.approx(0.533, abs=1e-3)
    assert path.focus == pytest.approx(P.DIATONIC) and path.spread < 1e-9 and path.wandering < 1e-9
    assert (P.key_path(stub(np.tile(g_major, (40, 1))), 1).places() == 1).all()
    a_minor = scale(9, 11, 0, 2, 4, 5, 7)                     # the same notes as C major
    assert (P.key_path(stub(np.tile(a_minor, (10, 1))), 1).places() == 0).all()
    single = P.key_path(stub(np.tile(scale(7), (10, 1))), 1, smooth=1)
    assert np.allclose(single.radius(), 1.0)                  # one note: beyond the reach, at the rim
    assert np.allclose(single.xy()[0], [np.sin(np.angle(single.z[0])), -np.cos(np.angle(single.z[0]))])

    rng = np.random.default_rng(1)
    noisy = np.tile(c_major, (64, 1)) + 0.15 * rng.random((64, 12))
    noisy[32:] = np.tile(g_major, (32, 1)) + 0.15 * rng.random((32, 12))
    silent = np.zeros(64, bool)
    silent[10] = True
    raw = P.key_path(stub(noisy, silent), 1, smooth=1)
    smooth = P.key_path(stub(noisy, silent), 1, smooth=8)
    assert not raw.valid[10] and smooth.wandering < raw.wandering
    assert (smooth.places()[:24] == 0).all() and (smooth.places()[40:] == 1).all()
    x, y = smooth.xy()[50]
    assert smooth.beat_near(x, y, within=1e-6) is not None and smooth.beat_near(5.0, 5.0) is None
    assert smooth.beat_of(smooth.times[20] + 0.1) == 20

    emb = project.load_embedding("all")
    real = P.key_path(emb, int(emb.track_ids[0]))
    assert real.z.shape == real.times.shape and ((real.radius() >= 0) & (real.radius() <= 1)).all()
    assert real.valid.any() and 0 < real.focus <= 1
    none = P.key_path(SimpleNamespace(pitch_classes=None, times=np.zeros(3), durations=np.ones(3),
                                      parts=None, silent=np.zeros(3, bool), rows=lambda _t: slice(0, 3)), 1)
    assert not none.valid.any() and np.isnan(none.focus)


# ---- the chords of a separated song (harmony) ------------------------------------------------------------------------

BEAT = 0.5
PROGRESSION = [0, 9 + 12, 5, 7, 4 + 12, 2 + 12, 10, 0]      # C Am F G Em Dm B♭ C, four beats each


def played(chords, up=0, hits=0.0):
    """{part: (n, 84) notes} of made-up music, read from its sound: struck triads, their roots in the bass, and a voice
    that sings a third and a fifth; None is a rest. `hits`: noise at every beat, as drums that leak into the parts."""
    from hz441 import FeatureConfig
    from hz441.features.part_notes import beat_notes

    cfg = FeatureConfig()
    sr, beats = cfg.sample_rate, [c for c in chords for _ in range(4)]
    t = np.arange(int(BEAT * sr)) / sr
    rng = np.random.default_rng(0)

    def tone(midi, fall):
        f = 440 * 2 ** ((midi + up - 69) / 12)
        return sum(np.sin(2 * np.pi * h * f * t) / h ** 1.5 for h in range(1, 7)) * np.exp(-fall * t) * np.minimum(1, t / 0.01)

    sound = {"rest": [], "voice": [], "bass": []}
    for i, c in enumerate(beats):
        silent = np.zeros(len(t))
        root, third = (c % 12, 3 if c >= 12 else 4) if c is not None else (0, 0)
        none = c is None
        sound["rest"].append(silent if none else sum(tone(60 + (root + k) % 12, 3) for k in (0, third, 7)))
        sound["voice"].append(silent if none or i % 4 == 3 else tone(60 + root + (third, 7, third)[i % 4], 0.5))
        sound["bass"].append(silent if none else tone(36 + root, 2))
    burst = np.concatenate([rng.normal(size=len(t)) * np.exp(-40 * t) for _ in beats])
    n = len(beats)
    return {part: beat_notes(np.concatenate(x).astype(np.float32) * 0.2 + (hits * burst).astype(np.float32), cfg,
                             np.arange(n) * BEAT, np.full(n, BEAT), 0.0)["notes"] for part, x in sound.items()}


@pytest.mark.parametrize("hits", [0.0, 0.1])
def test_chords_of_made_up_music(hits):
    from hz441.analysis.harmony import chords

    found = chords(played(PROGRESSION, hits=hits))
    assert found.chord.tolist() == np.repeat(PROGRESSION, 4).tolist()
    assert np.allclose(found.chances.sum(axis=1), 1)
    assert np.median(found.sure) > 0.9


def test_chords_move_with_the_song():
    """Known in one key, known in all: a song five semitones higher has the same chords, five semitones higher."""
    from hz441.analysis.harmony import chords

    up = [(c + 5) % 12 + (12 if c >= 12 else 0) for c in PROGRESSION]
    assert chords(played(PROGRESSION, up=5)).chord.tolist() == np.repeat(up, 4).tolist()

    rng, notes, higher = np.random.default_rng(1), {}, {}                           # so do the chances, of any notes
    for part in ("rest", "voice", "bass"):
        v = np.zeros((40, 84))
        v[:, 12:24] = rng.gamma(0.3, size=(40, 12))
        notes[part], higher[part] = v, np.roll(v, 5, axis=1)
    a, b = chords(notes).chances, chords(higher).chances
    assert np.allclose(np.roll(a[:, :12], 5, axis=1), b[:, :12]) and np.allclose(np.roll(a[:, 12:24], 5, axis=1), b[:, 12:24])
    assert np.allclose(a[:, 24], b[:, 24])


def test_no_chord_where_nothing_sounds():
    from hz441.analysis.harmony import NONE, chord_name, chords

    found = chords(played([0, None, None, 7]))
    assert found.chord.tolist() == [0] * 4 + [NONE] * 8 + [7] * 4
    silent = {part: np.zeros((6, 84), np.float32) for part in ("rest", "voice", "bass")}
    assert (chords(silent).chord == NONE).all()
    assert len(chords({part: v[:0] for part, v in silent.items()}).chord) == 0
    assert [chord_name(c) for c in (0, 21, NONE)] == ["C major", "A minor", "no chord"]
    assert [chord_name(c, short=True) for c in (3, 18, NONE)] == ["E♭", "F♯m", "–"]


def test_a_chord_outlasts_an_odd_beat():
    """One beat that says little keeps its neighbours' chord, and the reader is less sure of it."""
    from hz441.analysis.harmony import chords

    notes = played([0, 0])
    odd = {part: v.copy() for part, v in notes.items()}
    for part in odd:
        odd[part][4] = notes[part][0].mean()                                        # every note the same
    found = chords(odd)
    assert (found.chord == 0).all()
    assert found.sure[4] < found.sure[2]

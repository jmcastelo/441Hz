"""Feature extraction: beats, notes, pitch, percussion, modulation, keys, frames, scaling exponents, batches."""

import os

import numpy as np
import pytest
import soundfile as sf

from hz441 import FeatureConfig, Project
from hz441.features import extract_features
from hz441.features.batch import CRASHED, extract_library, process_track
from hz441.features.beats import tempo_path, track_beats
from hz441.features.extract import segment_boundaries
from hz441.progress import Cancelled

from helpers import SR, tone_song, song_files, ids_by_label


def test_beat_segmentation_follows_tempo():
    feats = extract_features(tone_song([220, 330, 440], bpm=120), FeatureConfig())
    assert feats.segmentation == "beats"
    assert 100 <= feats.tempo <= 140 or 50 <= feats.tempo <= 70  # tempo octave errors are acceptable
    assert np.median(feats.durations) == pytest.approx(60 / feats.tempo, rel=0.15)
    for name, value in feats.groups.items():
        assert value.shape[0] == feats.n_segments, name
        assert np.isfinite(value).all(), name
    for name in ("rms_std", "centroid_std", "flatness_std", "onset_std"):
        assert (feats[name] >= 0).all() and feats[name].max() > 0, name


def harmonic_tone(midis, seconds=4.0, partials=10, decay=0.7, seed=0):
    """Notes with decaying overtones (as an instrument), sounding together."""
    import librosa

    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros_like(t)
    for m in midis:
        f = librosa.midi_to_hz(m)
        for h in range(1, partials + 1):
            if h * f < SR / 2:
                x += 0.2 * decay ** (h - 1) * np.sin(2 * np.pi * h * f * t)
    return (x + 0.002 * np.random.default_rng(seed).standard_normal(len(t))).astype(np.float32)


def test_notes_across_octaves():
    from hz441.features.pitch import MIDI_LOW, N_NOTES, note_name, pitch_groups

    def strongest(midis, k):
        g = pitch_groups(harmonic_tone(midis), SR, 512)
        assert g["pitch"].shape[0] == g["notes"].shape[0] == N_NOTES and g["chroma"].shape[0] == 12
        mid = g["notes"][:, g["notes"].shape[1] // 4: -g["notes"].shape[1] // 4].mean(axis=1)
        return sorted(MIDI_LOW + np.argsort(-mid)[:k]), g

    # A single low note is that note, not its overtones (A3, E4, A4…), although they sound.
    found, g = strongest([45], 1)
    assert [note_name(m) for m in found] == ["A2"]
    energy = g["pitch"].mean(axis=1)
    assert energy[45 + 12 - MIDI_LOW] > energy[45 - MIDI_LOW] - 20     # the octave sounds strongly…
    notes = g["notes"].mean(axis=1)
    assert notes[45 + 12 - MIDI_LOW] < 0.2 * notes[45 - MIDI_LOW]       # …but is not a note
    # Its chroma is A, the fifth (E) well below: overtones are not pitch classes of their own.
    chroma = g["chroma"].mean(axis=1)
    assert int(np.argmax(chroma)) == 9 and chroma[4] < 0.3
    # A chord spread over octaves: bass E1, then A♭3 (G♯) and B4.
    found, _ = strongest([28, 56, 71], 3)
    assert [note_name(m) for m in found] == ["E1", "A♭3", "B4"]


def test_vqt_follows_the_tuning():
    """A song tuned 0.3 semitone sharp: the grid moves by the whole offset, so each note's energy
    lands in the centre bin of its triple (not in the bin a third of a semitone above)."""
    from hz441.features.pitch import BINS, MIDI_LOW, estimate_tuning, vqt

    x = harmonic_tone([45.3, 52.3])                          # A2 and E3, both 0.3 semitone sharp
    tuning = estimate_tuning(x, SR)
    assert tuning == pytest.approx(0.3, abs=0.05)
    C = vqt(x, SR, 512, tuning).mean(axis=1).reshape(-1, BINS)    # (notes, the triple's 3 bins)
    for m in (45, 52, 57, 64):                                # the two notes and their octaves
        assert int(np.argmax(C[m - MIDI_LOW])) == 1, m


def test_pitch_measures():
    from hz441.features.pitch import bass_classes, pitch_groups, register, shares, spread

    def frames(midis):
        n = pitch_groups(harmonic_tone(midis), SR, 512)["notes"].T      # rows = frames
        return n[len(n) // 4: -len(n) // 4]

    lone = frames([45])
    assert np.median(register(lone)) == pytest.approx(45, abs=0.5)     # A2
    assert np.median(spread(lone)) < 3
    chord = frames([28, 56, 71])                                        # E1, A♭3, B4
    assert np.median(spread(chord)) > 10
    bass = bass_classes(chord).mean(axis=0)
    assert int(np.argmax(bass)) == 4 and 0.2 < bass.sum() < 0.9        # the bass is on E, part of the notes
    assert np.allclose((shares(chord) ** 2).sum(axis=1), 1, atol=1e-4)
    # Rows without notes take the song's median register, not a jump to some arbitrary pitch.
    with_gap = np.vstack([lone, np.zeros((40, lone.shape[1]))])
    r = register(with_gap)[:, 0]
    assert np.isfinite(r).all() and r[-1] == pytest.approx(np.median(r[:len(lone)]))
    assert (shares(with_gap)[-40:] == 0).all() and (bass_classes(with_gap)[-40:] == 0).all()


def test_no_pulse_falls_back_to_fixed_grid():
    cfg = FeatureConfig(segment_seconds=0.5)
    starts, grid = segment_boundaries(n_frames=431, frame_rate=SR / 512, cfg=cfg, beat_frames=np.array([10]))
    assert grid == "fixed"
    assert np.all(np.diff(starts) == round(0.5 * SR / 512))


def test_short_beats_are_merged():
    cfg = FeatureConfig(min_segment_seconds=0.2)
    fr = SR / 512
    beats = np.arange(0, 1000, 4)  # every 4 frames ~ 0.09 s, too short
    starts, grid = segment_boundaries(1000, fr, cfg, beats)
    assert grid == "beats"
    assert np.diff(starts).min() >= round(0.2 * fr)


def onsets(times, seconds, level=1.0, seed=0):
    """An onset envelope with a hit at each time over a little noise."""
    env = np.random.default_rng(seed).uniform(0, 0.05, int(seconds * SR / 512)).astype(np.float32)
    env[np.round(np.asarray(times) * SR / 512).astype(int)] += level
    return env


def found(times, beats):
    """The share of the times with a beat within 70 ms."""
    return np.mean(np.abs(np.asarray(times)[:, None] - beats[None] * 512 / SR).min(axis=1) <= 0.07)


def test_beats_follow_a_change_of_tempo():
    """Both tempos of a song are tracked, and a steady song keeps one."""
    cfg = FeatureConfig()
    frame = 512 / SR                                                # beats of 28 and 22 frames: 92 and 117 a minute
    slow, fast = np.arange(0.5, 40, 28 * frame), np.arange(40, 79.5, 22 * frame)
    beats = track_beats(onsets(np.concatenate([slow, fast]), 80), cfg)
    assert found(slow[4:-4], beats.frames) > 0.95 and found(fast[4:-4], beats.frames) > 0.95
    path = tempo_path(onsets(slow, 40), cfg)
    assert len(path) == int(40 * SR / 512) and np.ptp(path) == 0 and path[0] == pytest.approx(60 / (28 * frame))
    silent = track_beats(np.zeros(500, np.float32), cfg)
    assert len(silent.frames) == 0 and silent.tracked == 0 and silent.tempo == 0


def test_beats_reach_the_end_of_a_song():
    """A held ending is cut into beats, told apart from the clear ones; it does not make a pulse."""
    cfg = FeatureConfig()
    env = onsets(np.arange(0.5, 40, 0.5), 60)                       # 40 s of beats, 20 s held
    beats = track_beats(env, cfg)
    starts, grid = segment_boundaries(len(env), SR / 512, cfg, beats.frames, beats.tracked)
    lengths = np.diff(np.append(starts, len(env)))
    assert grid == "beats" and lengths.max() <= 2 * np.median(lengths) and lengths.min() >= round(0.2 * SR / 512)
    assert 39 < beats.last * 512 / SR < 41 and beats.tempo == pytest.approx(120, rel=0.04)
    assert 35 < np.sum(starts >= beats.last) < 45
    assert segment_boundaries(len(env), SR / 512, cfg, beats.frames, 10)[1] == "fixed"
    # A remainder shorter than the shortest segment joins the last beat.
    assert segment_boundaries(1000, SR / 512, cfg, np.append(np.arange(0, 990, 30), 996))[0][-1] == 960


def test_beats_start_at_their_hits():
    """Uneven hits over a held chord: the tracked beats lie on frames, late; placed, each starts just before
    its hit, to a millisecond or two. Without hits they move by the usual delay."""
    from hz441.features.beats import LEAD, USUAL_DELAY, find_hits, place_beats
    from hz441.features.extract import extract_features, modulation_envelopes

    g = np.random.default_rng(1)
    hits = 1.0 + np.arange(40) * 0.55 + g.normal(0, 0.01, 40)
    t = np.arange(int(24 * SR)) / SR
    y = 0.05 * sum(np.sin(2 * np.pi * f * t) for f in (220.0, 277.2, 329.6)) + g.normal(0, 0.01, len(t))
    burst = np.arange(int(0.2 * SR)) / SR
    for h in hits:
        i = int(round(h * SR))
        y[i:i + len(burst)] += 0.5 * g.normal(size=len(burst)) * np.exp(-burst / 0.04)
    y = y.astype(np.float32)
    cfg = FeatureConfig()
    f = extract_features(y, cfg)
    assert f.segmentation == "beats" and len(f.hits) == f.n_segments
    starts = f.times[f.hits]
    assert len(starts) >= 36
    error = (starts[:, None] - hits[None])[np.arange(len(starts)), np.abs(starts[:, None] - hits[None]).argmin(axis=1)]
    assert abs(np.median(error) + LEAD) < 0.006 and np.std(error) < 0.003           # a frame is 0.023 s
    assert np.median(f["groove"][f.hits, 0]) > 2 * np.median(f["groove"][f.hits, 1:])      # read from the hit
    # No hits: the usual delay, whatever small rises there are, and never before the song.
    env, rate = modulation_envelopes(np.zeros(SR * 5, np.float32), SR)
    late, clear = find_hits(env, rate, np.array([1.0, 2.0]))
    assert not clear.any() and np.allclose(late, np.array([1.0, 2.0]) - USUAL_DELAY)
    none = place_beats(track_beats(np.zeros(200, np.float32), cfg), env, rate, SR / 512)
    assert len(none.frames) == 0


def test_percussive_features_and_groove(project):
    """The percussive analysis: the groove reads each beat's click at its start; the percussive
    groups per beat and per frame; the block stored with a space and added to walks' coordinates."""

    from hz441.embedding.measures import PERCUSSIVE_COLUMNS, measure_values, percussive_block
    from hz441.features.frames import frame_features
    from hz441.matching import Corpus, groove_coords
    from hz441.walk import Walker, WalkOptions

    emb = project.load_embedding("all")
    tid = int(emb.track_ids[0])
    f = project.store.load(tid)
    n = f.n_segments
    g = f["groove"]
    assert g.shape == (n, 8) and np.allclose(g.mean(axis=1), 1.0, atol=1e-3)
    assert np.median(g[:, 0]) > 1.5 > np.median(g[:, 1:7])         # the click on every beat
    assert f["p_mfcc"].shape == (n, 13)
    assert ((f["p_share"] >= 0) & (f["p_share"] <= 1)).all() and (f["p_rms"] <= f["rms"] + 1e-6).all()
    assert measure_values(f, "perc_loudness").shape == (n, 1) and measure_values(f, "perc_timbre").shape == (n, 12)
    # Per frame, the same groups (the groove read over a beat from each frame).
    from hz441.audio import load_audio
    ff = frame_features(load_audio(project.tracks()[tid].path, project.cfg.sample_rate), project.cfg,
                        beat_seconds=float(np.median(f.durations)), fine_mels=0)
    assert ff["groove"].shape == (ff.n_frames, 8) and ff["p_mfcc"].shape == (ff.n_frames, 13)
    # Stored with the space, as the feature cache gives it; filled in for a space saved without it.
    assert emb.percussive.shape == (emb.n_segments, PERCUSSIVE_COLUMNS)
    assert np.allclose(emb.percussive[emb.rows(tid)], percussive_block(f))
    emb.percussive = None
    emb.save(project.space_dir() / "all.npz")
    assert project.load_embedding("all").percussive.shape == (emb.n_segments, PERCUSSIVE_COLUMNS)
    emb = project.load_embedding("all")
    # Added to the coordinates at a share of their variance (none: the coordinates).
    audible = ~emb.silent
    assert groove_coords(emb, 0.0) is emb.coords or np.array_equal(groove_coords(emb, 0.0), emb.coords)
    X = groove_coords(emb, 0.25)
    k = emb.coords.shape[1]
    assert X.shape == (emb.n_segments, k + PERCUSSIVE_COLUMNS)
    assert np.isclose(X[audible, k:].var(axis=0).sum(), 0.25 * emb.coords[audible].var(axis=0).sum(), rtol=1e-3)
    assert Corpus(emb, groove=0.25).X.shape[1] == k + PERCUSSIVE_COLUMNS
    # Walks judge jumps on blocks, the percussion one among them: on it alone, or as Present, a walk
    # keeps the rules (with variety, a walk that ran out of songs once jumped back into the piece it
    # had just played).
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))
    for weights in ((("percussion", 1.0),), ()):
        w = walker.start(emb.rows(tid).start, WalkOptions(piece=1.5, weights=weights))
        w.more(20.0)
        rows = [r for p in w.plan.pieces for r in range(p.row, p.row + p.beats)]
        assert len(w.plan.pieces) > 2 and len(rows) == len(set(rows))


def test_modulation(project):
    """The modulation spectrum: a tone whose amplitude moves at 5 Hz puts its depth in the 3–6 Hz
    band and reads a rate near 5 Hz, at 30 Hz in 24–48 Hz; a steady tone and silence read the floor;
    a quieter copy reads the same; per beat in the cache and per frame alike."""
    from hz441.audio import load_audio
    from hz441.embedding.measures import measure_values, modulation_depth, modulation_rate
    from hz441.features.extract import (MOD_FLOOR, MOD_RATES, modulation_at, modulation_envelopes,
                                        modulation_segments)
    from hz441.features.frames import frame_features

    sr = 22050
    t = np.arange(sr * 6) / sr
    carrier = np.sin(2 * np.pi * 700 * t)                   # in the 400–1 000 Hz band (the third)

    def spectrum(y):
        env, rate = modulation_envelopes(y, sr)
        return modulation_at(env, rate, np.array([3.0]))

    steady = spectrum(carrier)       # the other bands hold only the window's leakage: masked
    assert np.allclose(steady, MOD_FLOOR, atol=1e-3)
    assert np.allclose(spectrum(0 * carrier), MOD_FLOOR)
    for fm, band in ((5.0, 1), (30.0, 4)):
        y = carrier * (1 + 0.5 * np.sin(2 * np.pi * fm * t))
        m = spectrum(y)
        assert m.shape == (1, 30) and m.reshape(6, 5)[2].argmax() == band
        assert np.allclose(spectrum(0.1 * y), m, atol=1e-3)            # independent of loudness
        only = np.full((1, 30), MOD_FLOOR, dtype=np.float32)          # the tone's band alone
        only[0, 10:15] = m[0, 10:15]
        flat = np.full((1, 30), MOD_FLOOR, dtype=np.float32)
        assert modulation_depth(only)[0, 0] > modulation_depth(flat)[0, 0] + 1
        assert abs(np.log2(fm) - 3 * modulation_rate(only)[0, 0] + 2 * modulation_rate(flat)[0, 0]) < 0.6
    # With no modulation, the rate reads the middle of its range (in octaves).
    assert np.isclose(modulation_rate(flat)[0, 0], np.log2(np.sqrt(np.array(MOD_RATES[:-1]) * MOD_RATES[1:])).mean())
    # The stored group per beat, and the same per frame (frames inside a beat read as it does).
    emb = project.load_embedding("all")
    tid = int(emb.track_ids[0])
    f = project.store.load(tid)
    assert f["modulation"].shape == (f.n_segments, 30)
    assert measure_values(f, "mod_depth").shape == measure_values(f, "mod_rate").shape == (f.n_segments, 1)
    signal = load_audio(project.tracks()[tid].path, project.cfg.sample_rate)
    ff = frame_features(signal, project.cfg, beat_seconds=float(np.median(f.durations)), fine_mels=0)
    assert ff["modulation"].shape == (ff.n_frames, 30)
    frame = np.round((f.times + f.durations / 2) * ff.frame_rate).astype(int)
    assert np.corrcoef(ff["modulation"][frame].ravel(), f["modulation"].ravel())[0, 1] > 0.99
    frame_rate = project.cfg.sample_rate / project.cfg.hop_length
    again = modulation_segments(*modulation_envelopes(signal, sr), f.times * frame_rate, ff.n_frames, frame_rate)
    assert np.allclose(again, f["modulation"], atol=1e-4)
    # In the space: the two scalars stored with it.
    assert np.allclose(emb.scalar("mod_rate")[emb.rows(tid)], measure_values(f, "mod_rate")[:, 0], atol=1e-5)


def test_tonnetz_and_harmonic_change():
    from hz441.embedding.measures import measure_values
    from hz441.features.frames import FrameFeatures
    from hz441.features.pitch import MIDI_LOW, harmonic_change, tonnetz

    def chord(*classes, octave=3):
        row = np.zeros(84)
        for c in classes:
            row[12 * (octave - 1) + c] = 1.0         # column 0 is C1 (MIDI_LOW)
        return row

    assert MIDI_LOW % 12 == 0
    rows = np.array([chord(0), chord(7), chord(0, 4, 7), chord(0, 4, 7), np.zeros(84), chord(2, 6, 9)])
    t = tonnetz(rows)
    assert np.allclose(t[0], [1, 0, 1, 0, 0.5, 0])                  # C on every rim, at angle 0
    assert np.allclose(t[1, :2], [np.cos(np.pi / 6), np.sin(np.pi / 6)])  # G: one step round the fifths
    assert 0.4 < np.linalg.norm(t[2, :2]) < 0.8                       # a triad lies inside the circle
    assert np.allclose(t[4], 0)                                       # no notes
    assert np.allclose(tonnetz(np.vstack([chord(0, octave=2), chord(0, octave=6)])), t[0])  # octaves alike
    d = harmonic_change(rows)[:, 0]
    assert d[0] == 0 and d[1] > 1 and d[3] == 0                       # start; C → G; a held chord
    assert d[4] == 0 and d[5] == 0                                    # next to a beat without notes
    # Per frame: from one beat (here 4 frames) to the next, as per beat.
    frames = np.repeat(rows[[0, 0, 1, 1]], 4, axis=0)
    ff = FrameFeatures(frame_rate=8.0, groups={"notes": frames}, beat_seconds=0.5,
                       song={"notes_level": float(np.percentile(frames.sum(1), 90))})
    v = measure_values(ff, "harmonic_change")[:, 0]
    assert v[:8].max() == 0 and v[8:12].max() > 0.5 and np.isclose(v[11], d[1], atol=1e-5)


def test_key_track_and_holds():
    from hz441.analysis.keys import CLEAR, holds, key_track, place_name, profiles, steps
    from hz441.analysis.state_names import MAJOR
    from hz441.features.pitch import pitch_classes

    def key(tonic, n):                                # n beats of a major key's profile as pitch classes
        p = np.roll(MAJOR, tonic) - MAJOR.min() * 0.9
        return np.tile(p / p.sum(), (n, 1))

    notes = np.zeros((3, 84))
    notes[0, 12 + 7] = 1.0                            # G2
    notes[1, [0, 40]] = [1.0, 3.0]                    # C1 and E4
    pc = pitch_classes(notes)
    assert pc[0, 7] == 1 and np.isclose(pc[1, 0], 0.25) and np.isclose(pc[1, 4], 0.75) and pc[2].sum() == 0
    major, minor = profiles()
    assert np.allclose(np.linalg.norm(major, axis=1), 1) and np.allclose(major.sum(axis=1), 0)
    assert major[1].argmax() == 7                                     # place 1: G major
    assert minor[0].argmax() == 9 and place_name(9) == "E♭ major / C minor"          # its relative minor: A
    assert steps(0, 11) == 1 and steps(0, 6) == 6 and steps(3, 9) == 6
    # Song 1: C major, G major (one step), F♯ major (a tritone from C); song 2: C major, a silent gap,
    # C major; song 3: every pitch class alike (no key).
    p = np.vstack([key(0, 48), key(7, 48), key(6, 48), key(0, 20), key(0, 4), key(0, 20),
                   np.full((16, 12), 1 / 12)])
    offsets = np.array([0, 144, 188, 204])
    silent = np.zeros(len(p), bool)
    silent[164:168] = True
    places, clarity = key_track(p, offsets, silent)
    assert places.dtype == np.int8 and clarity.dtype == np.float32
    assert np.all(places[4:44] == 0) and np.all(places[52:92] == 1) and np.all(places[100:140] == 6)
    mid = np.r_[8:40, 56:88, 104:136]                                 # away from the changes
    assert clarity[mid].min() >= CLEAR and np.all(clarity[164:168] == 0) and np.all(clarity[188:] == 0)
    h = holds(places, clarity, offsets, silent, cap=200)
    assert 92 <= h[0] <= 100                          # C holds through G (one step) up to F♯
    assert 44 <= h[50] <= 52 and h[143] == 1           # G holds to F♯; a song's last beat
    assert h[144] == 20 and h[168] == 20               # silence and the song's end stop a hold
    assert h[188] == 16                                # unclear beats never break one
    assert holds(places, clarity, offsets, silent)[0] == 64      # capped


@pytest.mark.slow("starts and ends processes")
def test_extraction_can_be_cancelled(tmp_path):
    music = tmp_path / "music"
    music.mkdir()
    n = song_files(music)
    p = Project(tmp_path / "data")
    p.add_source(music)
    p.scan()

    def cancel_after_first(stage, done, total):
        if done >= 1:
            raise Cancelled

    with pytest.raises(Cancelled):
        p.extract(workers=1, progress=cancel_after_first)
    remaining = len(p.library.pending(p.cfg.key))
    assert 0 < remaining < n
    assert p.extract(workers=2) == (remaining, 0)  # resumes where it stopped


def crashing_task(track_id, path, data_dir, cfg):
    """The real per-song task, except that files named crash*.wav kill their worker process."""
    if os.path.basename(path).startswith("crash"):
        os._exit(1)
    return process_track(track_id, path, data_dir, cfg)


@pytest.mark.slow("starts processes again")
def test_a_song_crashing_its_worker_does_not_stop_the_run(tmp_path):
    music = tmp_path / "music"
    music.mkdir()
    names = ["a.wav", "b.wav", "crash1.wav", "d.wav", "e.wav", "crash2.wav", "g.wav", "h.wav"]
    for i, name in enumerate(names):
        sf.write(music / name, tone_song([220 + 55 * i], seconds_each=3, seed=i), SR)
    p = Project(tmp_path / "data")
    p.add_source(music)
    p.scan()
    pending = sorted(p.library.pending(p.cfg.key), key=lambda t: t.path)   # a.wav first: numba's warm-up

    seen = []
    ok, err = extract_library(p.library, p.cfg, workers=3, tracks=pending, task=crashing_task,
                              progress=lambda done, total, *_: seen.append((done, total)))
    assert (ok, err) == (6, 2)
    assert seen == [(i, 8) for i in range(1, 9)]
    errors = dict(p.library.errors(p.cfg.key))
    assert {os.path.basename(path) for path in errors} == {"crash1.wav", "crash2.wav"}
    assert set(errors.values()) == {CRASHED}
    assert all(p.store.exists(t.id) for t in pending if "crash" not in t.path)
    assert p.library.pending(p.cfg.key) == []


def test_frame_features_match_beats(project):
    """Per-frame analysis uses the stored feature code: frames averaged per beat give the beat values,
    and a space's model places frames close to where their beats are."""
    from hz441.embedding.measures import space_matrix
    from hz441.features.frames import analyse_file

    emb = project.load_embedding("all")
    tid = ids_by_label(project, emb)["low"]
    ff = analyse_file(project.tracks()[tid].path, project.cfg, beat_seconds=0.5)
    assert ff.n_frames == pytest.approx(ff.duration * ff.frame_rate, abs=2)
    assert ff["mel_fine"].shape == (ff.n_frames, 128)
    beats = project.store.load(tid, ("rms",))
    starts = np.round(beats.times * ff.frame_rate).astype(int)
    per_beat = np.add.reduceat(ff["rms"][:, 0], starts) / np.diff(np.append(starts, ff.n_frames))
    assert np.allclose(per_beat, beats["rms"][:, 0], rtol=1e-3, atol=1e-6)

    c = project.load_model("all").transform(np.nan_to_num(space_matrix(ff, emb.measures)))
    rows = emb.rows(tid)
    avg = np.array([c[a:b].mean(0) for a, b in zip(starts, np.append(starts[1:], ff.n_frames))])
    assert np.corrcoef(avg[:, 0], emb.coords[rows][:, 0])[0, 1] > 0.9


def test_scaling_exponents(project):
    """Short-scale DFA: white noise, 1/f and a random walk; the ten series from frame groups (rests
    clipped, register and spread held through frames without notes); too short or silent songs have
    none; a song's exponents saved, loaded and summarised."""
    from hz441.analysis.profiles import VERSION, stat_columns
    from hz441.features.fluctuation import (DFA_SCALES, MIN_FRAMES, SCALING_SERIES, dfa, scaling_exponents,
                                            scaling_series)

    assert DFA_SCALES[0] == 16 and DFA_SCALES[-1] == 86 and len(DFA_SCALES) == 8 and MIN_FRAMES == 344
    rng = np.random.default_rng(0)
    n = 8000
    f = np.fft.rfftfreq(n)
    spectrum = rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))
    spectrum[1:] /= np.sqrt(f[1:])
    spectrum[0] = 0
    assert abs(dfa(rng.normal(size=n)) - 0.5) < 0.1
    assert abs(dfa(np.fft.irfft(spectrum, n)) - 1.0) < 0.1
    assert abs(dfa(np.cumsum(rng.normal(size=n))) - 1.5) < 0.1
    assert np.isnan(dfa(rng.normal(size=MIN_FRAMES - 1))) and not np.isnan(dfa(rng.normal(size=MIN_FRAMES)))
    assert np.isnan(dfa(np.ones(n)))                    # a series that does not vary

    # Made-up frame groups: 2 s of silence, 20 s of sound with a rest in the middle, 1 s of silence; notes
    # only in the first half of the sound.
    m = 1000
    rms = np.full(m, 0.1)
    rms[:86], rms[-43:] = 0.0, 0.0
    rms[500:520] = 1e-6                                  # a rest, far below the silence level: clipped
    notes = np.zeros((84, m))
    notes[40 + (np.arange(m) // 50) % 5, np.arange(m)] = 1.0
    notes[45 + (np.arange(m) // 20) % 7, np.arange(m)] = 0.5         # a second voice: the spread varies
    notes[:, 500:] = 0.0
    chroma = np.zeros((12, m))
    chroma[(np.arange(m) // 50) % 12, np.arange(m)] = 1.0
    chroma[:, 500:] = 0.0
    frames = {"rms": rms[None] * (1 + 0.3 * rng.random(m)), "centroid": 1000 * (1 + rng.random((1, m))),
              "flatness": rng.random((1, m)), "onset": rng.random((1, m)), "p_rms": 0.05 * rng.random((1, m)) + 0.01,
              "p_share": rng.random((1, m)), "p_onset": rng.random((1, m)), "notes": notes, "chroma": chroma}
    series = scaling_series(frames)
    assert set(series) == set(SCALING_SERIES)
    assert len(series["loudness"]) == m - 86 - 43 and series["loudness"].min() == -50.0
    reg = series["register"]
    assert np.all(reg[500 - 86:] == reg[500 - 86 - 1])  # held through the frames without notes
    assert np.all(series["chroma_change"][500 - 86:] == 0)
    alphas = scaling_exponents(frames)
    assert set(alphas) == set(SCALING_SERIES) and all(np.isfinite(v) for v in alphas.values())
    assert abs(alphas["onset"] - 0.5) < 0.15            # random frames
    no_notes = dict(frames, notes=np.zeros((84, m)), chroma=np.zeros((12, m)))
    assert set(scaling_exponents(no_notes)) == set(SCALING_SERIES) - {"register", "pitch_spread", "chroma_change"}
    assert scaling_exponents(dict(frames, rms=np.zeros((1, m)))) == {}                  # silent
    short = {k: v[:, :300] for k, v in frames.items()}
    assert scaling_exponents(short) == {}               # under 8 s

    # The library's songs: their exponents stored with their features and summarised.
    tid = int(project.load_embedding("all").track_ids[0])
    feats = project.store.load(tid)
    assert set(feats.scaling) == set(SCALING_SERIES) and all(np.isfinite(v) for v in feats.scaling.values())
    assert feats.scaling["loudness"] < 0.5            # a click on every beat: as regular as can be
    keys = [c.key for c in stat_columns(project.cfg)]
    assert VERSION == 7 and [k for k in keys if k.startswith("scaling.")] == [f"scaling.{s}" for s in SCALING_SERIES]
    prof = project.song_profiles()
    row = prof.row(tid)
    for s in SCALING_SERIES:
        assert np.isclose(row[keys.index(f"scaling.{s}")], feats.scaling[s], atol=1e-4)
    assert prof.stat("scaling.loudness").fmt(1.234) == "1.23" and len(prof.columns_of("scaling")) == 10


@pytest.mark.slow("analyses a song twice")
def test_an_excerpt_reads_as_the_whole_song(tmp_path):
    from hz441.analysis.meters import SongMeters
    from hz441.audio import load_audio
    from hz441.config import FeatureConfig
    from hz441.embedding.measures import measure_values
    from hz441.features.extract import extract_features
    from hz441.features.frames import analyse_file
    from hz441.features.store import FeatureStore

    cfg = FeatureConfig()
    path = tmp_path / "song.wav"
    sf.write(path, tone_song([110, 247, 330, 165, 440], seconds_each=6, seed=3), SR)
    feats = extract_features(load_audio(path, cfg.sample_rate), cfg)
    store = FeatureStore(tmp_path / "data", cfg)
    store.save(7, feats)
    song = store.frame_song(7)
    assert set(song) >= {"tuning", "notes_level", "register_fill", "pitch_top"}

    whole = analyse_file(str(path), cfg, 0.5)
    part = analyse_file(str(path), cfg, 0.5, span=(12.0, 18.0), song=song)
    assert part.duration < 11 and part.covers(15.0) and not part.covers(25.0) and whole.covers(25.0)
    k0 = int(round(part.start * whole.frame_rate))
    rows = np.arange(int((12.0 - part.start) * whole.frame_rate), int((18.0 - part.start) * whole.frame_rate))
    for name in ("mel", "rms", "notes", "centroid_std"):
        assert np.allclose(part[name][rows], whole[name][k0 + rows], atol=1e-3), name
    for name in ("register", "pitch_spread", "pitch", "bass"):
        assert np.allclose(measure_values(part, name)[rows], measure_values(whole, name)[k0 + rows], atol=1e-3), name
    a, b = SongMeters(whole), SongMeters(part)
    for t in (12.5, 15.0, 17.5):
        ra, rb = a.at(t), b.at(t)
        assert np.allclose(ra.scalars, rb.scalars, atol=1e-3) and np.allclose(ra.notes, rb.notes, atol=1e-3)
        assert ra.bass == rb.bass

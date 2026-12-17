import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hz441 import FeatureConfig, Project
from hz441.analysis import (PassageIndex, novelty, run_lengths, self_similarity, similar_songs,
                                    state_histogram, transition_matrix)
from hz441.embedding import MEASURES, SCALARS, STANDARD_SPACES, fit_layouts, fit_states, suggest_n_states
from hz441.embedding.measures import PERCUSSIVE, space_weights
from hz441.features import extract_features
from hz441.features.batch import CRASHED, extract_library, process_track
from hz441.features.extract import segment_boundaries
from hz441.progress import Cancelled

SR = 22050


def tone_song(freqs, seconds_each=8.0, bpm=120.0, seed=0):
    """A test 'song': sections of different pitches with a click on every beat."""
    rng = np.random.default_rng(seed)
    parts = []
    for f in freqs:
        t = np.arange(int(seconds_each * SR)) / SR
        parts.append(0.3 * np.sin(2 * np.pi * f * t) + 0.15 * np.sin(2 * np.pi * 2 * f * t))
    x = np.concatenate(parts)
    beat = int(SR * 60 / bpm)
    click = np.exp(-np.arange(400) / 60.0) * rng.standard_normal(400)
    for start in range(0, len(x) - 400, beat):
        x[start:start + 400] += 0.8 * click
    return (x + 0.005 * rng.standard_normal(len(x))).astype(np.float32)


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


def test_novelty_peaks_at_section_change():
    a = np.tile([1.0, 0.0, 0.0], (40, 1))
    b = np.tile([0.0, 1.0, 0.0], (40, 1))
    x = np.vstack([a, b]) + 0.01 * np.random.default_rng(0).standard_normal((80, 3))
    nov = novelty(self_similarity(x), kernel_size=16)
    assert abs(int(np.argmax(nov)) - 40) <= 2


def test_run_lengths():
    states, lengths = run_lengths(np.array([3, 3, 1, 1, 1, 2, 3]))
    assert states.tolist() == [3, 1, 2, 3]
    assert lengths.tolist() == [2, 3, 1, 1]


def song_files(music):
    songs = {
        "low.wav": tone_song([110, 165, 220], seed=1),
        "high.wav": tone_song([880, 1320, 990], seed=2),
        "mixed.wav": tone_song([220, 880, 330], seed=3),
        # 4 s of silence, then music: the intro must be marked silent.
        "quiet_intro.wav": np.concatenate([np.zeros(4 * SR, np.float32), tone_song([440, 660], seed=4)]),
    }
    for name, x in songs.items():
        sf.write(music / name, x, SR)
    sf.write(music / "low_copy.flac", songs["low.wav"], SR)
    (music / "notes.txt").write_text("not audio")
    return len(songs) + 1


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("lib")
    music = root / "music"
    music.mkdir()
    n = song_files(music)

    p = Project(root / "data")
    p.add_source(music)
    result = p.scan()
    assert result.added == n
    ok, err = p.extract(workers=2)
    assert (ok, err) == (n, 0)
    p.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=6, per_track=100)
    return p


# The tests that fit layouts run on one worker when the tests run in parallel (pytest-xdist,
# `--dist loadgroup`): UMAP and its neighbour search compile their Numba code in each process that
# first uses them, about half a minute, so once rather than in every worker.
LAYOUTS = pytest.mark.xdist_group("layouts")


def ids_by_label(project, emb):
    return {project.label(t): int(t) for t in emb.track_ids}


def test_rescan_is_incremental(project):
    result = project.scan()
    assert result.added == 0 and result.unchanged == 5 and not result.changed
    assert project.library.pending(project.cfg.key) == []
    assert project.stale_spaces() == []


def test_embedding_layout(project):
    emb = project.load_embedding("all")
    assert len(emb.track_ids) == 5
    assert emb.offsets[-1] == emb.n_segments == len(emb.times) == len(emb.states) == len(emb.silent)
    assert emb.coords.shape[1] == 8
    for tid in emb.track_ids:
        times = emb.track_times(tid)
        assert np.all(np.diff(times) > 0)
        assert emb.segment_at(tid, times[3] + 0.01) == emb.rows(tid).start + 3


def test_silence_is_marked_and_excluded(project):
    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    rows = emb.rows(ids["quiet_intro"])
    silent, times = emb.silent[rows], emb.times[rows]
    assert silent[times < 3.0].all()          # the silent intro
    assert not silent[times > 5.0].any()      # the music after it
    assert (emb.states[rows][silent] == -1).all()
    assert (emb.states[~emb.silent] >= 0).all()
    assert state_histogram(emb, ids["quiet_intro"]).sum() == pytest.approx(1.0)
    others = [i for label, i in ids.items() if label != "quiet_intro"]
    assert not any(emb.silent[emb.rows(t)].any() for t in others)


def test_blocks_share_equal_weight(project):
    feats = project.store.load(next(iter(project.tracks())))
    w = space_weights(feats, STANDARD_SPACES["all"])
    # "all" has every measure: 64 spectral + 12 chroma + 84 notes + 12 bass + 19 mfcc + 8 dynamics +
    # 2 register + 1 harmonic change + 8 groove + 12 percussive timbre + 3 percussive scalars + 30
    # modulation + 2 modulation scalars columns; each block sums to 1 in variance: harmonic change
    # shares harmony's, the percussion one block, the modulation one.
    assert STANDARD_SPACES["all"] == tuple(MEASURES) and STANDARD_SPACES["percussion"] == PERCUSSIVE
    assert STANDARD_SPACES["modulation"] == ("modulation", "mod_depth", "mod_rate")
    assert len(w) == 64 + 12 + 84 + 12 + 19 + 8 + 2 + 1 + 23 + 32 and len(SCALARS) == 16
    blocks = {"spectrum": np.r_[0:64], "harmony": np.r_[64:76, 201], "pitch": np.r_[76:160],
              "bass": np.r_[160:172], "timbre": np.r_[172:191], "dynamics": np.r_[191:199],
              "register": np.r_[199:201], "percussion": np.r_[202:225], "modulation": np.r_[225:257]}
    for name, cols in blocks.items():
        assert np.isclose((w[cols] ** 2).sum(), 1.0), name



def test_percussive_features_and_groove(project):
    """The percussive analysis: the groove reads each beat's click at its start; the percussive
    groups per beat and per frame; the block stored with a space and added to walks' coordinates."""
    import dataclasses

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
    # A walk judged with the groove keeps the rules (and without: with variety, a walk that ran out of
    # songs once jumped back into the piece it had just played).
    for share in (0.25, 0.0):
        walker = Walker(emb, project.tracks(), groove=share)
        w = walker.start(emb.rows(tid).start, dataclasses.replace(WalkOptions(pieces="adaptive", min_piece=2,
                                                                              max_piece=4), groove=share))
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
    starts = np.round(f.times * frame_rate).astype(int)
    again = modulation_segments(signal, sr, starts, ff.n_frames, frame_rate)
    assert np.allclose(again, f["modulation"], atol=1e-4)
    # In the space: the two scalars stored with it.
    assert np.allclose(emb.scalar("mod_rate")[emb.rows(tid)], measure_values(f, "mod_rate")[:, 0], atol=1e-5)


def test_components_are_described(project):
    emb = project.load_embedding("all")
    assert emb.composition.shape == (8, len(emb.measures))
    assert np.allclose(emb.composition.sum(axis=1), 1.0, atol=1e-5)
    assert emb.scalar_corr.shape == (8, len(SCALARS))
    assert np.all(np.abs(emb.scalar_corr) <= 1.0)
    info = project.space_info("all")
    assert len(info["components"]) == 8 and all(info["components"])


def test_single_measure_space(project):
    emb = project.fit("harmony", ["harmony"], n_states=4)
    assert emb.measures == ("harmony",)
    assert emb.coords.shape[1] == 12  # capped at the measure's 12 columns
    assert "harmony" in project.embeddings()
    project.delete_space("harmony")
    assert "harmony" not in project.embeddings()


def test_gmm_states_and_bic(project):
    emb = project.load_embedding("all")
    fit_states(emb, n_states=4, method="gmm")
    assert emb.n_states == 4
    active = ~emb.silent
    assert (emb.states[active] >= 0).all() and (emb.states[~active] == -1).all()
    assert ((emb.state_confidence[active] > 0) & (emb.state_confidence[active] <= 1)).all()
    bic = suggest_n_states(emb, candidates=(2, 4, 8), sample=2000)
    assert [n for n, _ in bic] == [2, 4, 8] and all(np.isfinite(b) for _, b in bic)


@LAYOUTS
def test_layouts(project, monkeypatch):
    from hz441.embedding import layouts as lay

    emb = project.load_embedding("all")
    audible = int((~emb.silent).sum())
    searches = []
    original = lay.Placement.__init__

    def counted(self, *a, **k):
        searches.append(1)
        original(self, *a, **k)

    monkeypatch.setattr(lay.Placement, "__init__", counted)
    names = fit_layouts(emb, ["tsne", "umap", "pacmap", "densmap", "nope"], tsne_exaggeration=4.0, tsne_dof=0.5,
                        sample=audible // 2)                                      # half placed from neighbours
    assert names == ["umap", "densmap", "pacmap", "tsne"] and len(searches) == 1   # neighbours found once
    for name in names:
        xyz = emb.layouts[name]
        assert xyz.shape == (emb.n_segments, 3) and np.isfinite(xyz).all()
        assert float(np.abs(np.median(xyz[~emb.silent], axis=0)).max()) < 1e-3   # centred on the audible beats
        settings = emb.settings["layouts"][name]
        assert settings["start"] == "pca" and settings["sample"] == audible // 2
        assert settings["placement"] == lay.LAYOUTS[name].placement
    assert emb.settings["layouts"]["tsne"]["exaggeration"] == 4.0 and emb.settings["layouts"]["tsne"]["dof"] == 0.5
    # The same sample in every layout; nearest placement puts a segment by one sampled segment.
    rows = lay.sample_rows(emb.silent, audible // 2)
    placement = lay.Placement(emb.coords[:, :lay.DIMS], rows)
    fitted = np.random.default_rng(1).normal(size=(len(rows), 3)).astype(np.float32)
    near, mean = placement.place(fitted, "nearest"), placement.place(fitted, "mean")
    assert np.array_equal(near[rows], fitted) and np.array_equal(mean[rows], fitted)
    nearest = fitted[placement.index[:, 0]]
    gap = np.linalg.norm(near[placement.rest] - nearest, axis=1)
    assert np.median(gap) < 0.5 * np.median(np.linalg.norm(mean[placement.rest] - nearest, axis=1))
    with pytest.raises(ValueError):
        fit_layouts(dataclasses.replace(emb, silent=np.ones(emb.n_segments, bool), layouts={}), ["umap"])
    # Estimates: the reference's times with its 8 threads, longer on fewer (Amdahl), dof ≠ 1 slower.
    est = lay.estimate_seconds(["umap", "tsne"], 1_100_000, 1_060_000, threads=8)
    assert 150 < est < 200 and lay.estimate_seconds(["tsne"], 1_100_000, 1_060_000, tsne_dof=0.5, threads=8) > est
    assert lay.scaled(10.0, 50.0, 8) == pytest.approx(10.0) and lay.scaled(10.0, 50.0, 1) == pytest.approx(50.0)
    assert est < lay.estimate_seconds(["umap", "tsne"], 1_100_000, 1_060_000, threads=2) < 4 * est
    # Saved and loaded under their names.
    emb.save(project.space_dir() / "layouts_test.npz")
    back = type(emb).load(project.space_dir() / "layouts_test.npz")
    assert set(back.layouts) == set(names) and np.allclose(back.layouts["tsne"], emb.layouts["tsne"])
    (project.space_dir() / "layouts_test.npz").unlink()


@LAYOUTS
def test_legacy_umap_loads_under_its_name(project, tmp_path):
    from hz441.embedding.axes import saved_key_candidates
    from hz441.project import _upgrade_info

    emb = project.load_embedding("all")
    emb.save(tmp_path / "x.npz")
    with np.load(tmp_path / "x.npz", allow_pickle=False) as z:
        arrays = dict(z)
    xyz = np.random.default_rng(0).normal(size=(emb.n_segments, 3)).astype(np.float32)
    for density, name in ((True, "densmap"), (False, "umap"), (None, "umap")):     # M17 densMAP, plain, pre-M17
        settings = json.loads(str(arrays["settings"])) if "settings" in arrays else {}
        settings["umap"] = {"init": "pca"} if density is None else {"init": "pca", "density": density}
        old = {k: v for k, v in arrays.items() if not k.startswith("layout_")}
        old.update(umap=xyz, settings=np.array(json.dumps(settings)))
        np.savez(tmp_path / "old.npz", **old)
        back = type(emb).load(tmp_path / "old.npz")
        assert list(back.layouts) == [name] and np.allclose(back.layouts[name], xyz)
        assert "umap" not in back.settings
        assert back.settings["layouts"][name]["init"] == "pca"
    info = _upgrade_info({"settings": {"umap": True, "umap_density": True, "n_states": 4},
                          "layouts": {"pca": {}, "umap": {"neighbours": 0.1}}})
    assert info["settings"] == {"layouts": ["densmap"], "n_states": 4}
    assert set(info["layouts"]) == {"pca", "densmap"}
    assert _upgrade_info({"settings": {"umap": False}})["settings"] == {"layouts": []}
    assert _upgrade_info({"settings": {"umap": True}})["settings"] == {"layouts": ["umap"]}
    assert saved_key_candidates("umap:all:1") == ["layout:all:umap:1", "layout:all:densmap:1"]
    assert saved_key_candidates("pc:all:1") == ["pc:all:1"]


def test_layout_quality():
    from hz441.embedding.layout_quality import describe, layout_quality

    rng = np.random.default_rng(0)
    centres = np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0]], float)
    full = np.vstack([c + rng.normal(0, 1, (200, 3)) for c in centres])
    q = layout_quality(full, full)
    assert q["neighbours"] == 1.0 and q["rho"] > 0.999 and q["rho_far"] > 0.999 and q["beats"] == 600
    noise = layout_quality(full, rng.normal(size=full.shape))
    assert noise["neighbours"] < 0.1 and abs(noise["rho"]) < 0.1
    moved = full.copy()
    moved[400:] -= [30, 0, 0]          # the third clump moved to the other end: clumps kept, distances not
    m = layout_quality(full, moved)
    assert m["neighbours"] > 0.95 and m["rho_far"] < 0.5
    silent = np.zeros(600, bool)
    silent[::3] = True
    garbled = full.copy()
    garbled[silent] = rng.normal(size=(200, 3)) * 50        # silent beats are left out
    s = layout_quality(full, garbled, silent)
    assert s["neighbours"] == 1.0 and s["beats"] == 400
    assert describe(q).startswith("neighbours kept 100 % · distances ρ 1.00") and describe(None) == ""


@LAYOUTS
def test_layouts_measured_and_computed_alone(project):
    info = project.space_info("all")
    assert set(info["layouts"]) == {"pca"} and 0 < info["layouts"]["pca"]["neighbours"] <= 1
    emb = project.fit("layout_test", ["timbre", "loudness"], n_components=4, n_states=4, per_track=100,
                      layouts=["pacmap", "umap"], tsne_dof=0.5)
    info = project.space_info("layout_test")
    assert set(info["layouts"]) == {"pca", "umap", "pacmap"} and info["settings"]["layouts"] == ["umap", "pacmap"]
    assert info["settings"]["tsne_dof"] == 0.5
    # Computing layouts alone keeps the space's components, states and other layouts.
    again = project.compute_layouts("layout_test", ["tsne"], tsne_exaggeration=2.0)
    assert np.array_equal(again.coords, emb.coords) and np.array_equal(again.states, emb.states)
    assert np.array_equal(again.layouts["umap"], emb.layouts["umap"])
    assert again.settings["layouts"]["tsne"]["dof"] == 0.5          # the space's own dof kept
    info = project.space_info("layout_test")
    assert set(info["layouts"]) == {"pca", "umap", "pacmap", "tsne"}
    assert info["settings"]["layouts"] == ["umap", "pacmap", "tsne"] and info["settings"]["tsne_exaggeration"] == 2.0
    # A space described in M17 terms reads in the new ones.
    path = project.space_dir() / "layout_test.json"
    old = json.loads(path.read_text())
    old["settings"].pop("layouts")
    old["settings"].update(umap=True, umap_density=True)
    old["layouts"] = {"pca": old["layouts"]["pca"], "umap": old["layouts"]["umap"]}
    path.write_text(json.dumps(old))
    info = project.space_info("layout_test")
    assert info["settings"]["layouts"] == ["densmap"] and set(info["layouts"]) == {"pca", "densmap"}
    project.delete_space("layout_test")


def test_context_shares():
    from hz441.embedding.context import fit_context, state_shares, states_signature
    from hz441.embedding.model import Embedding

    # One song of 6 beats (states 0 0 1 silent 2 2) and one of 2 silent beats.
    states = np.array([0, 0, 1, -1, 2, 2, -1, -1], np.int32)
    durations = np.array([1, 1, 2, 1, 1, 1, 1, 1], np.float32)
    n = len(states)
    emb = Embedding(name="src", measures=("timbre",), coords=np.zeros((n, 2), np.float32),
                    track_ids=np.array([1, 2]), offsets=np.array([0, 6, 8]), times=np.arange(n, dtype=np.float32),
                    durations=durations, explained_variance_ratio=np.ones(2, np.float32), silent=states < 0,
                    composition=np.ones((2, 1)), scalar_corr=np.zeros((2, 3)), states=states,
                    state_centers=np.zeros((3, 2)))
    shares, valid = state_shares(emb, 1)
    assert valid.tolist() == [True] * 6 + [False, False]          # a window of silence only: no context
    assert np.allclose((shares[valid] ** 2).sum(1), 1)            # square roots of shares
    assert np.allclose(shares[0] ** 2, [1, 0, 0])                 # beats 0, 1: state 0 only (window stops at the song)
    assert np.allclose(shares[1] ** 2, [0.5, 0.5, 0])             # beats 0-2: 1 + 1 of state 0, 2 of state 1
    assert np.allclose(shares[3] ** 2, [0, 2 / 3, 1 / 3])         # a silent beat takes its neighbours' context
    assert np.allclose(shares[5] ** 2, [0, 0, 1])                 # does not reach into the next song
    one, _ = state_shares(emb, 0)
    assert np.allclose(one[:6][~emb.silent[:6]] ** 2, np.eye(3)[[0, 0, 1, 2, 2]])
    ctx = fit_context(emb, window=2, n_components=2)
    assert ctx.aligned_with(emb) and ctx.name == "src context ±2" and ctx.measures == ("context",)
    assert ctx.settings["context"]["window"] == 2 and ctx.settings["context"]["states_signature"] == \
        states_signature(emb)
    assert np.array_equal(ctx.silent, emb.silent) and np.allclose(ctx.coords[6:], 0)
    assert ctx.component_label(0).startswith("states ")
    assert fit_context(emb, window=100).settings["context"]["window"] == 32      # clipped to the range
    with pytest.raises(ValueError):
        fit_context(dataclasses.replace(emb, states=None, state_centers=None))


@LAYOUTS
def test_context_space_fitted_and_refitted(project):
    from hz441.embedding.context import is_context

    ctx = project.fit_context_space("all context ±4", "all", window=4, n_components=6, n_states=4,
                                    layouts=["umap"])
    src = project.load_embedding("all")
    assert ctx.aligned_with(src) and ctx.n_states == 4 and "umap" in ctx.layouts
    info = project.space_info("all context ±4")
    assert is_context(info) and info["context"]["source"] == "all" and info["settings"]["window"] == 4
    assert set(info["layouts"]) == {"pca", "umap"} and info["components"][0].startswith("states ")
    assert project.load_model("all context ±4") is None
    assert "all context ±4" not in project.stale_spaces() + project.spaces_to_fit()
    back = project.load_embedding("all context ±4")
    assert np.allclose(back.coords, ctx.coords) and back.component_label(0) == ctx.component_label(0)
    # Its source refitted with other states: out of date, and refitted after its source.
    project.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=5, per_track=100)
    assert "all context ±4" in project.stale_spaces()
    assert project.spaces_to_fit(force=True)[-1] == "all context ±4"
    assert project.update_spaces(sel=1, only=["all context ±4"]) == ["All music/all context ±4"]
    assert project.stale_spaces() == [] and project.load_embedding("all context ±4").n_states == 4
    # Without its source it is left as it is.
    project.fit("other", ["timbre"], n_components=3, n_states=3, per_track=100)
    project.fit_context_space("other context ±8", "other", n_components=3, n_states=3)
    project.delete_space("other")
    assert "other context ±8" not in project.spaces_to_fit(force=True)
    with pytest.raises(ValueError):
        project.fit_context_space("all", "all")
    for name in ("other context ±8", "all context ±4"):
        project.delete_space(name)
    project.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=6, per_track=100)


@LAYOUTS
def test_context_space_in_the_gui(project):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.timeline import SongContext, song_series
    from hz441.embedding.axes import AxisSource
    from hz441.gui.app import MainWindow
    from hz441.gui.dialogs import FitDialog

    project.fit_context_space("all context ±8", "all", n_components=6, n_states=4, layouts=["densmap"])
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    # The Fit dialog: a context space opens in its mode with its settings; the name follows the source.
    dialog = FitDialog(project, w.jobs, name="all context ±8", sel=1, parent=w)
    spec = dialog.spec()
    assert spec["kind"] == "context" and spec["source"] == "all" and spec["window"] == 8 and "measures" not in spec
    assert not dialog.context_box.isHidden() and dialog.measures_box.isHidden() and dialog.silence.isHidden()
    dialog.window.setValue(4)
    assert dialog.spec()["name"] == "all context ±4"
    dialog.name.setCurrentText("passages")
    dialog.window.setValue(6)
    assert dialog.spec()["name"] == "passages"                    # a typed name stays
    dialog.kind.setCurrentIndex(0)
    assert dialog.spec()["kind"] == "sound" and not dialog.measures_box.isHidden()
    assert dialog.context_box.isHidden()
    sound = FitDialog(project, w.jobs, name="all", sel=1, parent=w)
    assert sound.spec()["kind"] == "sound" and sound.spec()["measures"]
    heads = [h.text() for h in sound.group_checks.values()]                       # a group per kind
    assert heads == ["Spectrum and timbre 2/2", "Pitch and harmony 6/6", "Dynamics 8/8", "Percussion 5/5",
                     "Modulation 3/3"]
    assert sound.total.text().startswith("24 measures, 257 numbers a beat")       # the columns of "all"
    sound.checks["mod_rate"].setChecked(False)
    sound.checks["modulation"].setChecked(False)
    modulation = sound.group_checks["Modulation"]
    assert modulation.text() == "Modulation 1/3" and modulation.checkState() == Qt.CheckState.PartiallyChecked
    assert sound.total.text().startswith("22 measures, 226 numbers a beat")
    modulation.click()                                                            # partly ticked: all ticked
    assert all(sound.checks[m].isChecked() for m in ("modulation", "mod_depth", "mod_rate"))
    modulation.click()                                                            # all ticked: none
    assert not any(sound.checks[m].isChecked() for m in ("modulation", "mod_depth", "mod_rate"))
    assert modulation.checkState() == Qt.CheckState.Unchecked
    sound.checks["mod_rate"].setChecked(True)
    assert sound.total.text().startswith("22 measures, 226 numbers a beat")
    # A standard space fitted with an older definition: out of date, and shown (and refitted) with the
    # definition as it is now; one fitted under a standard name with other measures keeps them.
    import json

    from hz441.project import space_measures
    path = project.space_dir(1) / "all.json"
    saved = path.read_text()
    info = json.loads(saved)
    info["measures"] = [m for m in info["measures"] if m not in ("groove", "harmonic_change")]
    path.write_text(json.dumps(info))
    assert "all" in project.stale_spaces(1) and space_measures("all", project.space_info("all", 1)) == STANDARD_SPACES["all"]
    old = FitDialog(project, w.jobs, name="all", sel=1, parent=w)
    assert all(cb.isChecked() for cb in old.checks.values()) and set(old.spec()["measures"]) == set(STANDARD_SPACES["all"])
    info["standard"] = False
    path.write_text(json.dumps(info))
    assert "all" not in project.stale_spaces(1)
    custom = FitDialog(project, w.jobs, name="all", sel=1, parent=w)
    assert not custom.checks["groove"].isChecked() and custom.checks["timbre"].isChecked()
    path.write_text(saved)
    assert "all" not in project.stale_spaces(1)
    # In the window: the toolbar, the 3D view with its layout, the components panel, the timelines.
    w.state.load_embedding("all context ±8")
    for _ in range(5):
        app.processEvents()
    view = w.docking.docks["view1"].widget()
    view._select([AxisSource.of_layout("all context ±8", "densmap", k).key() for k in range(3)])
    assert view.quality.text().startswith("layout: neighbours kept ")
    emb = w.state.embedding
    tid = int(emb.track_ids[0])
    ctx = SongContext(tid, emb, w.state.get_embedding, w.state.get_model, project.store, frames=object())
    s = song_series("pc:@:0", ctx, per_frame=True)
    assert not s.per_frame and len(s.times) == len(ctx.beat_times)    # per beat: no model to place frames
    w.close()
    project.delete_space("all context ±8")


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


def test_song_stats():
    from hz441.analysis.keys import CLEAR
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
    st = song_stats(emb, {"bass": {10: 0.4}, "loudness_smoothness": {10: 1.25, 20: 0.7}})
    assert len(STATS) == len(set(KEYS)) == 27 and all(s.tip for s in STATS)
    assert st.values.shape == (4, 27) and st.row(30) == 2 and st.row(99) == -1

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
    import dataclasses

    return dataclasses.replace(obj, **kw)


def test_tonnetz_axes_summaries_and_old_spaces(project, tmp_path):
    from hz441.analysis.profiles import stat_columns
    from hz441.analysis.songmap import _standardise, perspective_matrix
    from hz441.embedding.axes import TONNETZ_AXES, AxisSource, axis_ticks, display_scales, tonnetz_ticks, values

    emb = project.load_embedding("all")
    assert emb.tonnetz.shape == (emb.n_segments, 6) and emb.scalars.shape[1] == len(SCALARS)
    pc = emb.pitch_classes.astype(np.float64)
    assert pc.shape == (emb.n_segments, 12) and emb.pitch_classes.dtype == np.float16
    sums = pc.sum(axis=1)
    assert np.all((np.abs(sums - 1) < 0.01) | (sums == 0)) and (sums > 0).mean() > 0.5
    srcs = [AxisSource.of_tonnetz(0), AxisSource.of_tonnetz(1), AxisSource.time(True)]
    assert all(AxisSource.from_key(s.key()) == s for s in srcs) and srcs[0].short() == TONNETZ_AXES[0]
    cols = [values(s, None, emb) for s in srcs]
    scales = display_scales(srcs, cols, emb.silent)
    assert scales[0] == scales[1] and scales[0][0] == 0.0             # one scale, centred: circles stay round
    assert dict(tonnetz_ticks(0))[1.0] == "C" and dict(tonnetz_ticks(0))[-1.0] == "F♯"
    assert [t for _, t in axis_ticks(srcs[0], 0.4, 1.0)] == ["D B♭", "G F", "C"]
    # A space fitted before M20 (no Tonnetz, one scalar fewer) and M26 (no pitch classes) loads with
    # them read from the cache.
    path = project.space_dir() / "all.npz"
    with np.load(path, allow_pickle=False) as z:
        arrays = dict(z)
    old = {k: v for k, v in arrays.items() if k not in ("tonnetz", "pitch_classes")}
    old["scalars"] = arrays["scalars"][:, :-1]
    old["scalar_corr"] = arrays["scalar_corr"][:, :-1]
    np.savez(tmp_path / "old.npz", **old)
    keep = path.read_bytes()
    try:
        path.write_bytes((tmp_path / "old.npz").read_bytes())
        back = project.load_embedding("all")
        with np.load(path) as saved:                                  # saved back: read once only
            assert "tonnetz" in saved.files and saved["scalars"].shape[1] == len(SCALARS)
            assert "pitch_classes" in saved.files
    finally:
        path.write_bytes(keep)
    assert np.allclose(back.tonnetz, emb.tonnetz) and np.allclose(back.scalars, emb.scalars)
    assert np.array_equal(back.pitch_classes, emb.pitch_classes)
    assert back.scalar_corr.shape == emb.scalar_corr.shape
    assert np.allclose(back.scalar_corr[:, -1], emb.scalar_corr[:, -1], atol=1e-3)
    # Song summaries: harmonic change and the place on the circle of fifths; the Map's item keeps it round.
    keys = [c.key for c in stat_columns(project.cfg)]
    assert "harmonic_change.median" in keys and "fifths.x" in keys and "fifths.y" in keys
    profiles = project.song_profiles()
    x, columns = perspective_matrix(profiles, ["fifths"])
    assert [c.key for c in columns] == ["fifths.x", "fifths.y"] and x.shape == (len(profiles), 2)
    z = _standardise(np.array([[0.0, 0.0], [2.0, 0.2], [-2.0, -0.2]]), together=True)
    assert np.isclose(z[1, 0] / z[1, 1], 10)                          # one scale for both columns


@LAYOUTS
def test_layout_measures_shown_in_the_3d_view(project):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.embedding.axes import AxisSource
    from hz441.gui.app import MainWindow
    from hz441.gui.dialogs import FitDialog, LayoutsDialog

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    view = w.docking.docks["view1"].widget()
    view._select([AxisSource.pc("all", k).key() for k in (2, 0, 1)])          # PC1–3 in any order
    assert view.quality.text().startswith("layout: neighbours kept ")
    view.set_axis(2, AxisSource.of_measure("loudness").key())                 # other axes: no measures
    assert view.quality.text() == ""
    view._fill_presets()
    titles = [a.text() for a in view.presets.menu().actions()]
    assert titles[0] == "PC1–3 of 'all'" and not any("\t" in t for t in titles)   # measures: status line only
    # A layout: its own axes, preset and measures; the axes follow it to another base that has it.
    emb = w.state.embedding
    fit_layouts(emb, ["densmap"])
    view._on_embedding(emb)
    keys = [AxisSource.of_layout("all", "densmap", k).key() for k in range(3)]
    assert all(view.axis_boxes[0].findData(k) >= 0 for k in keys)
    assert view.axis_boxes[0].itemText(view.axis_boxes[0].findData(keys[0])) == "all · densMAP 1"
    view._fill_presets()
    titles = [a.text() for a in view.presets.menu().actions()]
    assert "densMAP of 'all'" in [t.split("\t")[0] for t in titles]
    view._select(keys)
    view._on_embedding(emb)
    assert [b.currentData() for b in view.axis_boxes] == keys
    # The Fit dialog: four layouts, t-SNE's settings only with t-SNE.
    dialog = FitDialog(project, w.jobs, name="all", sel=1, parent=w)
    assert dialog.spec()["layouts"] == [] and not dialog.layouts.dof.isEnabled()
    dialog.layouts.checks["tsne"].setChecked(True)
    dialog.layouts.checks["umap"].setChecked(True)
    dialog.layouts.dof.setValue(0.5)
    spec = dialog.spec()
    assert spec["layouts"] == ["umap", "tsne"] and spec["tsne_dof"] == 0.5 and spec["tsne_exaggeration"] == 1.0
    assert dialog.layouts.dof.isEnabled() and "about" in dialog.layouts.estimate.text()
    # The Tonnetz: its axes in the pickers, presets for fifths and thirds, harmonic change as a measure.
    tonnetz_keys = [AxisSource.of_tonnetz(i).key() for i in range(6)]
    assert all(view.axis_boxes[0].findData(k) >= 0 for k in tonnetz_keys)
    assert {"Circle of fifths", "Circle of fifths over time", "Circles of thirds", "Circle of minor thirds over time",
            "Circle of major thirds over time"} <= set(view._preset_keys())
    assert view._select(view._preset_keys()["Circle of major thirds over time"])
    assert view._select(view._preset_keys()["Circle of fifths over time"])
    assert view.axis_boxes[0].findData(AxisSource.of_measure("harmonic_change").key()) >= 0
    layouts = LayoutsDialog(project, "all", sel=1, parent=w)
    assert not layouts.ok.isEnabled() and layouts.choice.checks["umap"].text() == "UMAP"
    layouts.choice.checks["pacmap"].setChecked(True)
    assert layouts.ok.isEnabled() and layouts.spec()["names"] == ["pacmap"]
    w.close()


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


def test_removing_a_source_forgets_its_tracks(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    sf.write(a / "one.wav", tone_song([220], seconds_each=3), SR)
    sf.write(b / "two.wav", tone_song([330], seconds_each=3), SR)
    p = Project(tmp_path / "data")
    p.add_source(a)
    p.add_source(b)
    assert p.scan().added == 2
    p.extract(workers=1)
    gone = next(t for t in p.tracks().values() if t.path.endswith("one.wav"))
    assert p.store.exists(gone.id)
    assert p.remove_source(p.sources()[0]) == 1
    assert [t.path.rsplit("/", 1)[1] for t in p.tracks().values()] == ["two.wav"]
    assert not p.store.exists(gone.id)


def test_duplicate_is_nearest_match(project):
    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    index = PassageIndex(emb, n_dims=8, context=4)
    best = index.query(ids["low"], time=10.0, k=3)[0]
    assert best.track_id == ids["low_copy"]
    assert best.distance < 0.05  # FLAC copy is 16-bit quantised, so not exactly zero
    assert best.time == pytest.approx(10.0, abs=0.6)


def test_state_statistics(project):
    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    h = state_histogram(emb, ids["low"])
    assert h.sum() == pytest.approx(1.0)
    t = transition_matrix(emb)
    rows = t.sum(axis=1)
    assert np.all((np.isclose(rows, 1.0)) | (rows == 0))
    assert similar_songs(emb, ids["low"], k=1)[0][0] == ids["low_copy"]


@LAYOUTS
def test_axes_mix_sources(project):
    from hz441.embedding.axes import AxisSource, axis_ticks, display_coords, display_scales, values

    base = project.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=6, per_track=100)
    harmony = project.fit("harmony", ["harmony"], n_states=4)
    get = {"all": base, "harmony": harmony}.get
    assert base.aligned_with(harmony)
    assert base.scalars.shape == (base.n_segments, len(SCALARS))

    srcs = [AxisSource.pc("all", 0), AxisSource.pc("harmony", 0), AxisSource.of_measure("loudness")]
    cols = [values(s, get, base) for s in srcs]
    assert np.array_equal(cols[2], base.scalar("loudness"))
    xyz = display_coords(srcs, cols, base.silent)
    audible = xyz[~base.silent]
    assert np.allclose(np.median(audible, axis=0), 0, atol=1e-3)  # mixed sources: each axis centred

    same = [AxisSource.pc("all", k) for k in range(3)]
    xyz = display_coords(same, [values(s, get, base) for s in same], base.silent)
    spreads = xyz[~base.silent].std(axis=0)
    assert spreads[0] == pytest.approx(1.0, rel=1e-3) and spreads[2] < spreads[0]  # proportions kept

    for s in srcs + [AxisSource.of_layout("all", "tsne", 1)]:
        assert AxisSource.from_key(s.key()) == s

    # The scales place values on screen: ticks in units land where their values are drawn.
    xyz = display_coords(srcs, cols, base.silent)
    for i, (centre, spread) in enumerate(display_scales(srcs, cols, base.silent)):
        assert np.allclose((cols[i] - centre) / spread, xyz[:, i], atol=1e-4)
    assert axis_ticks(AxisSource.pc("all", 0), -3, 3) == []
    assert [t for _, t in axis_ticks(AxisSource.of_measure("loudness"), -38, -6)] == ["−30 dB", "−20 dB", "−10 dB"]
    assert [t for _, t in axis_ticks(AxisSource.of_measure("brightness"), np.log2(300), np.log2(4000))] == \
        ["500 Hz", "1 kHz", "2 kHz"]
    assert [t for _, t in axis_ticks(AxisSource.of_measure("register"), 40, 72)] == ["C3", "C4", "C5"]
    assert [t for _, t in axis_ticks(AxisSource.time(True), 0, 1)] == ["0%", "25%", "50%", "75%", "100%"]
    assert [t for _, t in axis_ticks(AxisSource.time(), 0, 250)] == ["0:00", "1:00", "2:00", "3:00", "4:00"]
    project.delete_space("harmony")


def test_scalars_filled_for_old_embeddings(project):
    path = project.data_dir / "embeddings" / project.cfg.key / "all.npz"
    emb = project.load_embedding("all")
    expected = emb.scalars.copy()
    emb.scalars = None
    emb.save(path)
    assert np.allclose(project.load_embedding("all").scalars, expected)


def test_hmm_states_are_smoother(project):
    emb = project.load_embedding("all")
    fit_states(emb, n_states=6, method="kmeans")
    switches_km = int((np.diff(emb.states) != 0).sum())
    fit_states(emb, n_states=6, method="hmm", sample=5000, p_stay=0.95)
    active = ~emb.silent
    assert (emb.states[active] >= 0).all() and (emb.states[~active] == -1).all()
    t = emb.state_transitions
    assert t.shape == (6, 6)
    rows = t.sum(axis=1)
    assert np.all(np.isclose(rows, 1.0, atol=1e-4) | (rows == 0)) and np.allclose(np.diag(t), 0)
    assert ((emb.state_confidence[active] > 0) & (emb.state_confidence[active] <= 1)).all()
    assert int((np.diff(emb.states) != 0).sum()) <= switches_km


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


def test_sticky_decoder_matches_plain_viterbi():
    from hz441.embedding._sticky import decode

    rng = np.random.default_rng(1)
    for _ in range(20):
        n, k, p = int(rng.integers(1, 40)), int(rng.integers(2, 6)), float(rng.uniform(0.3, 0.99))
        ll = rng.normal(size=(n, k)) * 3
        trans = np.full((k, k), np.log((1 - p) / (k - 1)))
        np.fill_diagonal(trans, np.log(p))
        # Plain O(K²) Viterbi and forward-backward.
        delta, back = ll[0] - np.log(k), np.zeros((n, k), int)
        for t in range(1, n):
            cand = delta[:, None] + trans
            back[t] = cand.argmax(axis=0)
            delta = cand.max(axis=0) + ll[t]
        path = [int(delta.argmax())]
        for t in range(n - 1, 0, -1):
            path.append(int(back[t, path[-1]]))
        path = path[::-1]
        from scipy.special import logsumexp
        alpha = np.zeros((n, k)); alpha[0] = ll[0] - np.log(k)
        for t in range(1, n):
            alpha[t] = ll[t] + logsumexp(alpha[t - 1][:, None] + trans, axis=0)
        beta = np.zeros((n, k))
        for t in range(n - 2, -1, -1):
            beta[t] = logsumexp(trans + (ll[t + 1] + beta[t + 1])[None, :], axis=1)
        post = np.exp(alpha + beta - logsumexp(alpha + beta, axis=1, keepdims=True))
        got_path, got_conf = decode(ll, np.log(p), np.log((1 - p) / (k - 1)))
        assert got_path.tolist() == path
        assert np.allclose(got_conf, post[np.arange(n), path], atol=1e-5)


def test_state_histograms_match_single_track(project):
    from hz441.analysis import state_histograms
    from scipy.spatial.distance import jensenshannon

    emb = project.load_embedding("all")
    h = state_histograms(emb)
    for i, tid in enumerate(emb.track_ids):
        assert np.allclose(h[i], state_histogram(emb, int(tid)))
    ids = ids_by_label(project, emb)
    best, dist = similar_songs(emb, ids["low"], k=1, histograms=h)[0]
    j = int(np.flatnonzero(emb.track_ids == best)[0])
    i = int(np.flatnonzero(emb.track_ids == ids["low"])[0])
    assert dist == pytest.approx(jensenshannon(h[i], h[j], base=2), abs=1e-6)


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


def test_state_tables(project):
    from hz441.analysis import (longest_run, run_lengths, state_profiles, state_shares,
                                        transition_counts, transition_matrix)

    emb = project.load_embedding("all")
    # Library-wide counts (vectorised) equal the sum of per-song counts.
    per_song = sum(transition_counts(emb, int(t)) for t in emb.track_ids)
    assert np.array_equal(transition_counts(emb), per_song)
    assert np.allclose(transition_matrix(emb).sum(axis=1)[per_song.sum(axis=1) - np.diag(per_song) > 0], 1)
    shares = state_shares(emb)
    assert shares.sum() == pytest.approx(1) and (shares >= 0).all()
    prof = state_profiles(emb, ["loudness", "brightness"])
    used = shares > 0
    assert prof.shape == (emb.n_states, 2) and np.all((prof[used] >= 0) & (prof[used] <= 1))

    tid = int(emb.track_ids[0])
    states, times = emb.track_states(tid), emb.track_times(tid)
    labels, lengths = run_lengths(states)
    s = int(labels[np.argmax(np.where(labels >= 0, lengths, -1))])
    t = longest_run(emb, tid, s)
    i = int(np.searchsorted(times, t))
    assert states[i] == s and (i == 0 or states[i - 1] != s)
    assert longest_run(emb, tid, emb.n_states + 5) is None


def test_playlist(tmp_path):
    from hz441.playlist import Entry, write_m3u

    write_m3u(tmp_path / "p.m3u8", [Entry("/m/a.flac", "A – Song", 200.0),
                                    Entry("/m/b.mp3", "B – Other", 180.0, start=30.5, stop=45.5)])
    text = (tmp_path / "p.m3u8").read_text(encoding="utf-8").splitlines()
    assert text == ["#EXTM3U", "#EXTINF:200,A – Song", "/m/a.flac", "#EXTINF:15,B – Other",
                    "#EXTVLCOPT:start-time=30.50", "#EXTVLCOPT:stop-time=45.50", "/m/b.mp3"]


def test_selections_resolve(project):
    from hz441.library import ALL_MUSIC

    lib = project.library
    every = project.selection_ids(ALL_MUSIC)
    assert len(every) == 5
    folder = lib.sources()[0]
    sid = lib.add_selection("folder", "folders", {"folders": [folder]})
    assert project.selection_ids(sid) == every
    low = lib.add_selection("lows", "rules", {"match": "all", "rules": [
        {"field": "path", "op": "contains", "value": "LOW"}]})          # case-insensitive
    assert sorted(project.label(t) for t in project.selection_ids(low)) == ["low", "low_copy"]
    either = lib.add_selection("either", "rules", {"match": "any", "rules": [
        {"field": "path", "op": "contains", "value": "low"}, {"field": "path", "op": "contains", "value": "high"}]})
    assert len(project.selection_ids(either)) == 3
    hand = lib.add_selection("hand", "manual", track_ids=every[:2])
    lib.add_to_selection(hand, [every[2]])
    lib.remove_from_selection(hand, [every[0]])
    assert project.selection_ids(hand) == every[1:3]
    with pytest.raises(ValueError):
        lib.delete_selection(ALL_MUSIC)
    for s in (sid, low, either, hand):
        project.delete_selection(s)
    assert [s.name for s in project.selections()] == ["All music"]


def test_rules_on_tags():
    from hz441.library import Track, rule_matches, rules_match

    t = Track(1, "/m/Pixies/Doolittle/01.flac", "Debaser", "Pixies", "Doolittle", "Rock", 1989, 1, 172.0)
    assert rule_matches(t, {"field": "year", "op": "between", "value": [1985, 1990]})
    assert not rule_matches(t, {"field": "year", "op": "between", "value": [1990, ""]})
    assert rule_matches(t, {"field": "genre", "op": "is", "value": "rock"})
    assert rule_matches(t, {"field": "artist", "op": "not_contains", "value": "doors"})
    assert not rules_match(t, {"match": "all", "rules": [{"field": "artist", "op": "is", "value": "pixies"},
                                                         {"field": "album", "op": "is_not", "value": "doolittle"}]})
    assert not rules_match(t, {"match": "all", "rules": []})


def test_selection_spaces_all_first_and_capped(project):
    lib = project.library
    sid = lib.add_selection("lows", "rules", {"match": "all", "rules": [
        {"field": "path", "op": "contains", "value": "low"}]}, standard="five")
    assert project.spaces_to_fit(sid)[0] == "all" and len(project.spaces_to_fit(sid)) == len(STANDARD_SPACES) == 8
    done = project.update_spaces(sel=sid, only=["all"])
    assert done == ["lows/all"]
    assert project.embeddings(sid) == ["all"] and project.spaces_to_fit(sid) == [
        "harmony", "timbre", "spectrum", "pitch", "dynamics", "percussion", "modulation"]
    emb = project.load_embedding("all", sel=sid)
    assert len(emb.track_ids) == 2
    audible = int((~emb.silent).sum())
    assert emb.n_states == min(64, max(8, audible // 50))       # capped for a small selection
    assert project.space_info("all", sid)["settings"]["n_states"] == 64
    assert "all" in project.embeddings()                         # All music is untouched
    lib.update_selection(sid, standard="all")
    assert project.spaces_to_fit(sid) == []
    project.delete_selection(sid)
    assert not project.space_dir(sid).exists()


def test_tags_and_one_time_refresh(tmp_path):
    import sqlite3

    import mutagen
    from hz441.library import Library

    music = tmp_path / "music"
    music.mkdir()
    sf.write(music / "song.flac", tone_song([220, 330], seconds_each=2.0), SR)
    tags = mutagen.File(str(music / "song.flac"), easy=True)
    tags.update({"title": "Song", "artist": "Band", "album": "Record", "genre": "Rock", "date": "1988-03-01",
                 "tracknumber": "3/12"})
    tags.save()
    lib = Library(tmp_path / "data")
    lib.add_source(music)
    lib.scan_sources()
    t = lib.tracks()[0]
    assert (t.title, t.artist, t.album, t.genre, t.year, t.tracknumber) == ("Song", "Band", "Record", "Rock", 1988, 3)
    assert t.duration == pytest.approx(4.0, abs=0.1)
    lib.close()
    # A catalog from before the extra tags: they are read once, without counting the file as changed.
    db = sqlite3.connect(tmp_path / "data" / "library.sqlite")
    db.execute("UPDATE tracks SET genre=NULL, year=NULL, tracknumber=NULL, duration=NULL")
    db.commit()
    db.close()
    lib = Library(tmp_path / "data")
    result = lib.scan_sources()
    assert result.unchanged == 1 and not result.changed and not result.changed_ids
    assert lib.tracks()[0].year == 1988



def test_tags_guessed_from_the_path(tmp_path):
    import sqlite3

    import mutagen
    from hz441.library import Library, fill_from_path, path_tags

    root = Path("/m")
    assert path_tags(root / "The Who/The Who - 1994 - 30 Years of Maximum R&B/CD 2/12 - Jaguar.mp3", root) == \
        {"artist": "The Who", "year": 1994, "album": "30 Years of Maximum R&B", "tracknumber": 12, "title": "Jaguar"}
    assert path_tags(root / "Pixies/Doolittle/05 Hey.flac", root) == \
        {"artist": "Pixies", "album": "Doolittle", "tracknumber": 5, "title": "Hey"}
    assert path_tags(root / "Pixies/1989 - Doolittle/1-05. Hey.flac", root) == \
        {"artist": "Pixies", "year": 1989, "album": "Doolittle", "tracknumber": 5, "title": "Hey"}
    assert path_tags(root / "Melody Gardot/Live In Europe (2018)/06. Thrill.flac", root) == \
        {"artist": "Melody Gardot", "album": "Live In Europe", "year": 2018, "tracknumber": 6, "title": "Thrill"}
    assert path_tags(root / "Carl Orff - Carmina Burana/Carl Orff - Carmina Burana - 02.mp3", root) == \
        {"artist": "Carl Orff", "album": "Carmina Burana", "tracknumber": 2, "title": "Carmina Burana - 02"}
    assert path_tags(root / "Pixies - Debaser.mp3", root) == {"artist": "Pixies", "title": "Debaser"}
    assert path_tags(root / "Pixies/Doolittle/07.mp3", root) == {"artist": "Pixies", "album": "Doolittle", "tracknumber": 7}
    # Real tags win; placeholders count as missing; numbers are not placeholders ("1999").
    tags = {"title": "Pista 05", "artist": "Unknown artist", "album": "Real", "year": None, "tracknumber": 9}
    out = fill_from_path(tags, root / "Pixies/1989 - Doolittle/05 Hey.flac", root)
    assert (out["title"], out["artist"], out["album"], out["year"], out["tracknumber"]) == ("Hey", "Pixies", "Real", 1989, 9)
    assert out["guessed"] == "title,artist,year"
    assert fill_from_path({"title": "1999"}, root / "Prince/1999/01 1999.mp3", root)["title"] == "1999"

    # Scanning: untagged files get guessed tags, a catalogue from before guessing gets them once.
    music = tmp_path / "music"
    folder = music / "Band" / "Band - 2001 - Record"
    folder.mkdir(parents=True)
    sf.write(folder / "04 - Some Song.flac", tone_song([220, 330], seconds_each=1.0), SR)
    sf.write(folder / "05 Tagged.flac", tone_song([220, 330], seconds_each=1.0), SR)
    tagged = mutagen.File(str(folder / "05 Tagged.flac"), easy=True)
    tagged.update({"title": "Its Own Title", "artist": "Band", "album": "Record", "date": "20010304"})
    tagged.save()
    lib = Library(tmp_path / "data")
    lib.add_source(music)
    result = lib.scan_sources()
    assert result.guessed == 2
    a, b = sorted(lib.tracks(), key=lambda t: t.path)
    assert (a.artist, a.album, a.year, a.tracknumber, a.title, a.label) == \
        ("Band", "Record", 2001, 4, "Some Song", "Band – Some Song")
    assert a.guessed_fields == ["title", "artist", "album", "year", "tracknumber"]
    assert (b.title, b.year, b.tracknumber, b.guessed_fields) == ("Its Own Title", 2001, 5, ["tracknumber"])
    lib.close()
    db = sqlite3.connect(tmp_path / "data" / "library.sqlite")
    db.execute("UPDATE tracks SET title=NULL, artist=NULL, album=NULL, year=NULL, tracknumber=NULL, guessed=NULL")
    db.commit()
    db.close()
    lib = Library(tmp_path / "data")
    result = lib.scan_sources()
    assert result.unchanged == 2 and not result.changed and result.guessed == 2
    assert sorted(t.title for t in lib.tracks()) == ["Its Own Title", "Some Song"]
    assert lib.scan_sources().guessed == 0        # once only
    lib.close()

def test_old_spaces_move_to_all_music(tmp_path):
    from hz441.embedding.model import embedding_dir

    data = tmp_path / "data"
    p = Project(data)
    root = embedding_dir(data, p.cfg.key)
    p.close()
    root.mkdir(parents=True, exist_ok=True)
    for suffix in (".npz", ".json", ".model.pkl"):
        (root / f"all{suffix}").write_bytes(b"x")
    p = Project(data)
    assert sorted(f.name for f in p.space_dir().iterdir()) == ["all.json", "all.model.pkl", "all.npz"]
    assert not any(f.is_file() for f in root.iterdir())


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


def test_timeline_series(project):
    from hz441.analysis.timeline import SongContext, resample, smooth, song_series, track_keys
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
        # Harmonic change: none from A3 to A5 (one pitch class), a step from A to E; same scale per frame.
        change = song_series("measure:harmonic_change", ctx, per_frame=per_frame)
        part = [change.values[i * third + third // 4: (i + 1) * third - third // 4] for i in range(3)]
        jump_ae = change.values[2 * third - third // 4: 2 * third + third // 4].max()
        assert part[1].max() < 0.2 and jump_ae > 0.5, (per_frame, part[1].max(), jump_ae)

    loud = song_series("measure:loudness", ctx)
    smoothed = smooth(loud, 4.0)
    assert np.diff(smoothed.values).std() < np.diff(loud.values).std()
    # Resampling onto another time axis: halfway through the song, outside it nothing.
    grid = np.array([0.0, 1.0, 2.0])
    out = resample(loud, grid, np.array([ctx.duration / 2, np.nan, ctx.duration + 5]))
    assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isnan(out[2])
    strip = resample(song_series("states", ctx), grid, np.array([1.0, np.nan, -1.0]))
    assert strip[0] >= -1 and strip[1] == strip[2] == -2


def test_log_axis_ticks():
    """Timelines label the curves of logarithmic measures in their units, at round values."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from hz441.gui.timelines_panel import unit_ticks

    rate = unit_ticks("measure:mod_rate", np.log2(2.5), np.log2(13.0))[0]
    assert [label for _, label in rate] == ["12.0 Hz", "6.0 Hz", "3.0 Hz"]   # a quarter of the range apart
    assert np.isclose(rate[-1][0], np.log2(3.0))
    depth = unit_ticks("measure:mod_depth", -1.5, 0.1)[0]
    assert [label for _, label in depth] == ["100 %", "20 %", "5 %"]
    assert unit_ticks("measure:brightness", 10.0, 10.5) is None        # under two round values: plain


def test_time_axis(project):
    from hz441.embedding.axes import AxisSource, values

    emb = project.load_embedding("all")
    secs = values(AxisSource.time(), lambda n: emb, emb)
    frac = values(AxisSource.time(fraction=True), lambda n: emb, emb)
    assert np.array_equal(secs, emb.times)
    for tid in emb.track_ids:
        f = frac[emb.rows(int(tid))]
        assert f[0] == 0 and 0.9 < f[-1] < 1 and np.all(np.diff(f) > 0)
    for s in (AxisSource.time(), AxisSource.time(fraction=True)):
        assert AxisSource.from_key(s.key()) == s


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
    from hz441.audition import SR, Mixer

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


def test_song_summaries(project):
    from hz441.analysis.profiles import ProfileStore, weighted_quantiles
    from hz441.features.pitch import note_name as note_of

    v = np.array([1.0, 2.0, 3.0, 100.0])
    assert weighted_quantiles(v, np.array([1.0, 1.0, 1.0, 0.0]), [0.5])[0] == pytest.approx(2.0)   # weight 0 ignored
    assert weighted_quantiles(np.array([np.nan, 5.0]), np.ones(2), [0.1, 0.9]).tolist() == [5.0, 5.0]

    ids = project.analysed_ids()
    prof = project.song_profiles()
    assert prof.track_ids.tolist() == ids and prof.values.shape == (len(ids), len(prof.stats))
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
    assert np.allclose(again.values, prof.values) and store.stale(ids) == []
    store.forget([t])
    assert ProfileStore(project.store).stale(ids) == [t]          # forgetting is stored
    assert t in store.get(ids)                                    # and the song is summarised again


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
        x, columns = perspective_matrix(profiles, list(ITEMS), np.zeros((0, 4)), np.zeros((0, 3)), np.zeros((0, 27)))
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


def test_outlines_in_3d():
    from hz441.analysis.songmap import outline3d

    cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    verts, tri, edges = outline3d(np.vstack([cube, [[0.5, 0.5, 0.5]]]))
    assert len(verts) == 9 and len(tri) == 12            # 6 square faces, two triangles each
    assert len(edges) == 12                               # the cube's 12 edges; no face diagonals
    sq = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1], [0.5, 0.5, 1]], float)
    verts, tri, edges = outline3d(sq)                     # coplanar: a flat square
    assert len(verts) == 4 and len(tri) == 2 and len(edges) == 4 and np.allclose(verts[:, 2], 1)
    verts, tri, edges = outline3d(np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], float))
    assert len(tri) == 0 and edges.tolist() == [[0, 1]] and np.allclose(sorted(verts[:, 0]), [0, 2])
    assert len(outline3d(np.zeros((1, 3)))[0]) == 0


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
    for start, change, end in found:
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
    for name, opts in PRESETS.items():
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


def test_walk(project):
    import dataclasses

    from hz441.audition import SR
    from hz441.shadow import render_shadow
    from hz441.walk import PRESETS, Walker, WalkOptions, describe

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    tracks = project.tracks()
    walker = Walker(emb, tracks)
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
    o = WalkOptions(pieces="fixed", every=4, look_back=0, look_ahead=2, variety=1, no_repeat=0, other_songs=True)
    plan = walker.walk(low.start + 2, o, seconds=6.0)
    pieces = check(plan, o)
    a, b = pieces[0], pieces[1]
    assert b.track_id == ids["low_copy"] and abs(b.start - (a.start + a.length)) < 0.05 and b.distance < 1e-3
    assert all(x.track_id != y.track_id for x, y in zip(pieces, pieces[1:]))     # other songs only

    # Fixed pieces: every N beats, shorter only where the song (or its sound) ends.
    o = WalkOptions(pieces="fixed", every=2, look_back=1, no_repeat=2)
    pieces = check(walker.walk(low.start, o, seconds=20.0), o)
    assert sum(p.beats == 2 for p in pieces) >= 0.6 * len(pieces)      # (few songs: runs meet played beats)
    # No repeats: a song is not jumped to within the last two pieces.
    songs = [p.track_id for p in pieces]
    assert all(songs[i] not in songs[max(1, i - 2):i] for i in range(1, len(songs)))

    # Adaptive pieces: between min and max beats (shorter only at a run's end).
    o = WalkOptions(pieces="adaptive", min_piece=3, max_piece=6, no_repeat=2)
    pieces = check(walker.walk(low.start, o, seconds=20.0), o)
    assert all(p.beats <= 6 for p in pieces) and sum(p.beats >= 3 for p in pieces) >= 0.8 * len(pieces)
    # A threshold lets pieces carry on past a bad window.
    o = WalkOptions(pieces="adaptive", min_piece=2, max_piece=3, threshold=0.05, no_repeat=2)
    pieces = check(walker.walk(low.start, o, seconds=20.0), o)
    assert max(p.beats for p in pieces) > 3

    # Endless: planned in stretches, it is the same walk as planned at once.
    o = WalkOptions(pieces="adaptive", min_piece=2, max_piece=6, variety=3, seed=5, no_repeat=2)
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
    for name, preset in PRESETS.items():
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
    import dataclasses
    import json

    from hz441.walk import Walker, WalkOptions, from_recipe, recipe_options, remove, to_recipe

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    tracks = project.tracks()
    walker = Walker(emb, tracks)
    low = emb.rows(ids["low"])
    o = WalkOptions(pieces="adaptive", min_piece=2, max_piece=6, variety=1, no_repeat=2)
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
    back, missing = from_recipe(data, emb, tracks)
    assert missing == ["Gone"] and len(back) == len(pieces) - 1
    moved = dict(data, pieces=[dict(d, track_id=-5) for d in data["pieces"][2:3]])     # found by path
    assert from_recipe(moved, emb, tracks)[0][0].track_id == pieces[2].track_id
    with pytest.raises(ValueError):
        recipe_options({"441hz": "shadow"})
    assert recipe_options(dict(data, options=dict(data["options"], future=1))) == o
    assert dataclasses.asdict(o) == data["options"]


def test_walk_steering(project, monkeypatch):
    """Journeys reach their goals in order and end there; routes are never worse at their worst
    junction than going straight; the anchor keeps a walk nearer; steered walks keep the rules."""
    import dataclasses

    from hz441 import walk as W
    from hz441.walk import ARRIVAL_BEATS, Walker, WalkOptions, rows_near, song_rows

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    walker = Walker(emb, project.tracks())
    low = emb.rows(ids["low"])
    o = WalkOptions(pieces="adaptive", min_piece=2, max_piece=4, variety=1, no_repeat=1)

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
    # The journey keeps the preset's pieces (fixed, 2 beats) until it arrives.
    f = dataclasses.replace(o, pieces="fixed", every=2)
    wf = walker.start(low.start + 2, f, goals=[song_rows(emb, ids["high"])])
    wf.more(600.0)
    assert wf.reached == 1 and all(p.beats <= 2 for p in wf.plan.pieces[:-1])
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
    o = WalkOptions(pieces="fixed", every=2, look_back=1, variety=3, seed=3, no_repeat=1)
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



def test_walk_holds_its_key(project):
    """Held, a walk's pieces end before their key breaks and its jumps land within a step of the key
    the piece held; off, or without pitch classes, walks are as before."""
    import dataclasses

    from hz441.analysis.keys import holds, steps
    from hz441.walk import PRESETS, Walker, WalkOptions

    emb = project.load_embedding("all")
    assert emb.pitch_classes is not None
    walker = Walker(emb, project.tracks())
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
    o = WalkOptions(pieces="adaptive", min_piece=2, max_piece=8, variety=1, no_repeat=1)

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
    bare = Walker(dataclasses.replace(emb, pitch_classes=None), project.tracks())
    assert not bare.has_keys and bare.keys() is None
    start = int(np.flatnonzero(~emb.silent)[3])
    plain = bare.walk(start, o, 60.0).pieces
    keyed = bare.walk(start, dataclasses.replace(o, key=1.0), 60.0).pieces
    assert [(p.row, p.beats) for p in plain] == [(p.row, p.beats) for p in keyed]
    fresh = Walker(emb, project.tracks())
    fresh.walk(start, o, 30.0)
    assert fresh._keys is None
    assert PRESETS["DJ"].key == 1.0 and all(p.key == 0 for n, p in PRESETS.items() if n != "DJ")


def test_walk_start_and_end(project):
    """A walk from a song's very beginning plays its lead-in; an ending is journeyed to from its time
    on and played to its song's real end, at the level it is entered at; resumed walks agree."""
    import dataclasses

    from hz441 import walk as W
    from hz441.walk import Ending, Walker, WalkOptions, song_end_rows, song_rows

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    walker = Walker(emb, project.tracks())
    o = WalkOptions(pieces="adaptive", min_piece=2, max_piece=4, variety=1, no_repeat=1)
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



def test_song_structure(project):
    """Labelled sections: a song made of three distinct sections in the order A B A B C B is read as
    that form, its parts covering every beat in order; short songs are one part."""
    from hz441.analysis.structure import MIN_BEATS, song_structure, track_structure

    rng = np.random.default_rng(3)
    centres = rng.normal(size=(3, 8)) * 4
    order, length = [0, 1, 0, 1, 2, 1], 32
    x = np.vstack([centres[s] + 0.3 * rng.normal(size=(length, 8)) for s in order])
    s = song_structure(x)
    assert s.form == "ABABCB" and s.labels == ("A", "B", "C")
    starts = np.array([p.start for p in s.parts])
    assert np.abs(starts - np.arange(0, len(x), length)).max() <= 2 and sum(p.beats for p in s.parts) == len(x)
    assert [p.start for p in s.of("A")][0] == 0 and abs(s.of("A")[1].start - 64) <= 2   # within the smoothing
    assert song_structure(x).form == s.form                        # deterministic
    # Parts follow one another and cover the song; a short song (or one label) is one part.
    assert song_structure(x[:MIN_BEATS - 1]).form == "A" and song_structure(x, labels=1).form == "A"
    assert song_structure(np.zeros((0, 8))).parts == ()
    emb = project.load_embedding("all")
    for tid in emb.track_ids:
        st = track_structure(emb, int(tid))
        rows = emb.rows(int(tid))
        assert st.parts[0].start == 0 and st.parts[-1].end == rows.stop - rows.start
        assert all(a.end == b.start for a, b in zip(st.parts, st.parts[1:]))
        assert st.form[0] == "A" and all(p.beats >= 8 for p in st.parts[1:-1])
        assert st == song_structure(emb.coords[rows])                # stored with the space as computed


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
    assert VERSION == 5 and [k for k in keys if k.startswith("scaling.")] == [f"scaling.{s}" for s in SCALING_SERIES]
    prof = project.song_profiles()
    row = prof.row(tid)
    for s in SCALING_SERIES:
        assert np.isclose(row[keys.index(f"scaling.{s}")], feats.scaling[s], atol=1e-4)
    assert prof.stat("scaling.loudness").fmt(1.234) == "1.23" and len(prof.columns_of("scaling")) == 10


def test_song_walk(project, monkeypatch):
    """Song walks: forms typed, named and from a structure; parts walked the first time and replayed
    after (cut within the part before, landing near the part's start); flexible slots; a poor return
    brings the next part; tempo per part; intro, outro or fade-out; re-roll; recipes."""
    import dataclasses
    import json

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
    walker = Walker(emb, project.tracks())
    o = WalkOptions(pieces="adaptive", min_piece=2, max_piece=4, variety=1, no_repeat=1)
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
        assert [(p.row, p.beats) for p in got[1:]] == [(p.row, p.beats) for p in body[1:]]
        assert body[0].row - S.LAND_BEFORE <= got[0].row < body[0].row + S.HEAD
        assert got[0].row + got[0].beats == body[0].row + body[0].beats
    for a, b in zip(tags, tags[1:]):                   # the part before a return keeps some of itself
        kept = sum(p.beats for p in ps if p.part == a)
        assert kept >= min(S.KEEP_BEATS, S.parse_form(form).length(a[0]) // 2)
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
            assert p.length / src == pytest.approx(want, rel=1e-6)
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


def test_walk_timeline(project):
    """A walk's tracks: each piece's stretch of its song on the walk's clock (stretched pieces
    squeezed), novelty and speed on the walk itself, and the walk-only tracks."""
    import dataclasses

    from hz441 import song as S
    from hz441.analysis import walk_timeline as WT
    from hz441.analysis.timeline import SongContext, song_series
    from hz441.walk import Walker, WalkOptions

    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    walker = Walker(emb, project.tracks())

    def context(tid):
        return SongContext(tid, emb, lambda name: emb, lambda name: None, project.store)

    o = WalkOptions(pieces="adaptive", min_piece=2, max_piece=4, variety=1, no_repeat=1, tempo="stretch")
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
    start, x = piece_audio(p, path, 0.04)
    assert abs(len(x) - round(2.04 * SR)) <= 1 and start == round(9.98 * SR)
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
    walk = Walker(emb, tracks).walk(low.start, WalkOptions(tempo="stretch", beat=beat, no_repeat=2), seconds=12.0)
    for q in walk.pieces:
        per_beat = q.length / q.beats
        assert 2 ** -0.5 - 1e-9 <= per_beat / beat <= 2 ** 0.5 + 1e-9
        assert abs(np.log2(per_beat / beat) - round(np.log2(per_beat / beat))) < 1e-6   # a power of 2 of it
    t = 0.0
    for q in walk.pieces:
        assert abs(q.at - t) < 1e-6
        t += q.length
    end = walk.pieces[-1].at + walk.pieces[-1].length
    audio = render_shadow(walk, paths, (0.0, end))
    assert abs(len(audio) / SR - end) < 0.01 and np.isfinite(audio).all()


def test_song_tree_groups():
    from hz441.gui.library_panel import song_tree
    from hz441.library import Track

    tracks = {1: Track(1, "/m/a", "Debaser", "Pixies", "Doolittle", "Rock; Alternative", 1989, 1),
              2: Track(2, "/m/b", "Hey", "Pixies", "Doolittle", "Rock", 1989, 5),
              3: Track(3, "/m/c", "Gigantic", "Pixies", "Surfer Rosa", "Rock", 1988, 7),
              4: Track(4, "/m/d", "Cut Your Hair", "Pavement", "Crooked Rain", None, 1994, 2),
              5: Track(5, "/m/Zed.mp3", None, None, None, None, None, None),
              6: Track(6, "/m/f", "Elephant", "The Pixies Tribute", None, None, None, None)}
    ids = [1, 2, 3, 4, 5, 6]
    assert song_tree("list", tracks, ids) == [(None, [4, 1, 3, 2, 6, 5])]
    assert song_tree("artist", tracks, ids) == [("Pavement", [4]), ("Pixies", [1, 3, 2]),
                                                ("The Pixies Tribute", [6]), ("Unknown artist", [5])]
    tree = dict(song_tree("artist_album", tracks, ids))
    assert tree["Pixies"] == [("Surfer Rosa", [3]), ("Doolittle", [1, 2])]     # by year, then track
    assert tree["The Pixies Tribute"] == [("Unknown album", [6])]
    assert dict(song_tree("genre", tracks, ids)) == {"Alternative": [1], "Rock": [1, 3, 2], "No genre": [4, 6, 5]}
    assert [g for g, _ in song_tree("decade", tracks, ids)] == ["1980s", "1990s", "No year"]
    states = {1: (2, "2 · loud"), 2: (0, "0 · quiet"), 3: (2, "2 · loud")}
    assert song_tree("state", tracks, ids, states.get) == [("0 · quiet", [2]), ("2 · loud", [1, 3]),
                                                           ("No sound state", [4, 6, 5])]


def test_style_fits_controls_and_wraps_tooltips():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication, QComboBox, QHBoxLayout, QPushButton, QToolTip, QWidget

    from hz441.gui.style import TIP_CHARS, install

    app = QApplication.instance() or QApplication([])
    install(app)
    w = QWidget()
    row = QHBoxLayout(w)
    box = QComboBox()
    box.addItems(["Off", "Waypoints, then the focused song"])
    button = QPushButton("New")
    row.addWidget(box)
    row.addWidget(button)
    row.addStretch(1)
    w.resize(900, 40)
    w.show()
    app.processEvents()
    first = box.width()
    longest = box.fontMetrics().horizontalAdvance("Waypoints, then the focused song")
    assert longest < first < longest + 60                # as wide as its longest entry, whichever shows
    box.setCurrentIndex(1)
    app.processEvents()
    assert box.width() == first
    box.addItem("A much longer entry added afterwards, which the list must make room for")
    app.processEvents()
    assert box.width() > first + 100
    assert button.width() < 70                           # not Fusion's 80 px minimum, nor stretched

    QToolTip.showText(QPoint(100, 100), "word " * 60)
    app.processEvents()
    label = next(x for x in app.topLevelWidgets() if x.objectName() == "qtooltip_label")
    assert label.wordWrap() and label.width() <= TIP_CHARS * label.fontMetrics().averageCharWidth() + 30
    QToolTip.hideText()
    w.close()



def test_forms_and_rows_fit_their_contents():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import (QApplication, QComboBox, QFormLayout, QLabel, QLineEdit, QPushButton,
                                   QSpinBox, QVBoxLayout, QWidget)

    from hz441.gui.flow_layout import wrap_row
    from hz441.gui.picker import PickerCombo
    from hz441.gui.style import install

    app = QApplication.instance() or QApplication([])
    install(app)
    dialog = QWidget()
    form = QFormLayout(dialog)
    spin, box, name = QSpinBox(), QComboBox(), QLineEdit()
    box.addItems(["k-means (fast)", "HMM"])
    form.addRow("Components", spin)
    form.addRow("Model", box)
    form.addRow("Name", name)
    dialog.resize(800, 200)
    dialog.show()
    app.processEvents()
    assert spin.width() <= spin.sizeHint().width() + 2         # fields at their natural width
    assert box.width() <= box.sizeHint().width() + 2
    assert name.width() > 600                                  # text fields still take the room
    dialog.close()

    picker = PickerCombo()
    picker.add("A song whose title is long enough to need a wide drop-down, really", 1)
    assert picker.minimumSizeHint().width() < picker.sizeHint().width() / 2   # it may give way
    short = PickerCombo()
    short.add("Off", 0)
    assert short.minimumSizeHint().width() == short.sizeHint().width()

    panel = QWidget()
    column = QVBoxLayout(panel)
    info = QLabel("whole songs aligned · alignment cost 0.42 · tempo ratio 1.03 · most passages match")
    info.setWordWrap(True)
    row = wrap_row(QPushButton("Jump"), [QLabel("A:"), picker], info)
    column.addWidget(row)
    column.addStretch(1)
    assert panel.minimumSizeHint().width() < 250               # a long label or picker doesn't widen it
    panel.resize(1400, 300)
    panel.show()
    app.processEvents()
    assert info.height() < 2 * info.fontMetrics().height()   # one line when there is room
    panel.resize(160, 300)
    app.processEvents()
    assert info.width() <= 160 and info.height() >= info.heightForWidth(info.width())   # wrapped, not cut
    panel.close()


def test_flow_layout_keeps_groups_together():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget

    from hz441.gui.flow_layout import FlowLayout

    app = QApplication.instance() or QApplication([])
    holder = QWidget()
    flow = FlowLayout(holder)
    a = [QPushButton(f"First {i}") for i in range(3)]
    b = [QPushButton(f"Second {i}") for i in range(3)]
    flow.add_group(a)
    flow.add_group(b)
    widest = max(sum(w.sizeHint().width() for w in g) + 2 * flow.spacing() for g in (a, b))
    for width, together in ((2000, True), (widest + 20, False)):
        flow.setGeometry(QRect(0, 0, width, 200))
        app.processEvents()
        assert len({w.y() for w in a}) == 1 and len({w.y() for w in b}) == 1     # each group on one line
        assert (a[0].y() == b[0].y()) == together                               # side by side when they fit
    flow.setGeometry(QRect(0, 0, 2000, 200))
    sep = flow._separators[1]
    assert a[-1].geometry().right() < sep.geometry().center().x() < b[0].x()    # a line between them
    assert flow.heightForWidth(2000) < flow.heightForWidth(widest + 20)


def test_suggest_states_for_a_space_not_fitted_yet(project):
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from hz441.gui.dialogs import FitDialog
    from hz441.gui.jobs import JobRunner

    # The preview is the space a fit makes, without saving it.
    saved = project.load_embedding("all")
    _, emb = project.preview_space(STANDARD_SPACES["all"], n_components=8, per_track=100)
    assert np.allclose(emb.coords, saved.coords, atol=1e-4) and emb.states is None

    app = QApplication.instance() or QApplication([])
    runner = JobRunner(project)
    dialog = FitDialog(project, runner, name="all")
    dialog.components.setValue(8)
    assert dialog._saved_matches(dialog.spec())                 # the saved space is used as it is
    dialog.name.setCurrentText("all renamed")                    # a new name: no file yet
    assert not dialog._saved_matches(dialog.spec())
    dialog.suggest.click()
    assert not dialog.suggest.isEnabled()
    t0 = time.time()
    while (runner.busy or not dialog.suggest.isEnabled()) and time.time() - t0 < 120:
        app.processEvents()
        time.sleep(0.01)
    assert dialog.suggest.isEnabled()
    assert dialog.suggestion.text().startswith(("lowest BIC", "not enough")), dialog.suggestion.text()
    assert "all renamed" not in project.embeddings()             # nothing saved
    runner.shutdown()


def test_picker_searches_grouped_entries():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    from hz441.gui.picker import PickerCombo

    app = QApplication.instance() or QApplication([])
    box = PickerCombo()
    songs = [(1, "The Who", "Who's Next", "Baba O'Riley"), (2, "The Who", "Who's Next", "Bargain"),
             (3, "Pixies", "Doolittle", "Debaser"), (4, "Pixies", "Doolittle", "Hey")]
    for tid, artist, album, title in songs:
        box.add(f"{artist} – {title}", tid, (artist, album), title)
    box.set_shortcuts(lambda: [("Checked songs", [4])])
    box.setCurrentIndex(box.findData(3))
    picked = []
    box.activated.connect(picked.append)
    box.show()

    def key(widget, k):
        app.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier))

    box.showPopup()
    pop = box._popup
    top = [pop.proxy.index(r, 0).data() for r in range(pop.proxy.rowCount())]
    assert top == ["Checked songs", "The Who  (2)", "Pixies  (2)"]
    shortcut = pop.proxy.index(0, 0, pop.proxy.index(0, 0))
    assert shortcut.data() == "Pixies – Hey"                       # shortcuts show their whole text
    assert pop.view.currentIndex().data() == "Debaser"             # the current entry, its group open
    assert not pop.view.isExpanded(pop.proxy.index(1, 0))          # other groups closed
    pop.search.setText("who bab")                                  # every word, any order
    assert pop.view.currentIndex().data() == "Baba O'Riley"
    key(pop.search, Qt.Key.Key_Down)                               # the only match: it stays chosen
    key(pop.search, Qt.Key.Key_Return)
    assert box.currentData() == 1 and picked == [0] and box._popup is None
    box.showPopup()
    box._popup.search.setText("doolittle")                         # a group's name finds its entries:
    key(box._popup.search, Qt.Key.Key_Down)                        # Hey (checked, first), then Debaser
    key(box._popup.search, Qt.Key.Key_Return)
    assert box.currentData() == 3
    box.showPopup()
    key(box._popup.search, Qt.Key.Key_Escape)
    assert box._popup is None and box.currentData() == 3
    box.close()


def test_new_walk_button_and_passage_markers_switch(project, monkeypatch):
    import sys

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))   # Qt slots report here
    w = MainWindow(project)
    w.show()
    for _ in range(20):
        app.processEvents()
    walks = w.docking.docks["walks"].widget()
    walks.new_button.click()                       # used to pass Qt's 'checked' flag as the start
    for _ in range(20):
        app.processEvents()
    assert not errors, errors
    walks.pause()
    walks.preset.setCurrentIndex(walks.preset.findData("Drift"))
    walks.palette_box.setValue(50)                 # the palette: an option kept across presets
    assert walks.options().palette == 0.5 and walks.preset.currentData() == "Drift"
    walks.preset.setCurrentIndex(walks.preset.findData("DJ"))
    assert walks.options().palette == 0.5 and walks.preset.currentData() == "DJ"
    # The key: DJ holds it; another strength is no longer DJ.
    assert walks.groups["Steering"].isAncestorOf(walks.key) and walks.key.isEnabled()
    assert walks.key.value() == 100 and walks.options().key == 1.0
    walks.key.setValue(50)
    assert walks.options().key == 0.5 and walks.preset.currentData() != "DJ"
    walks.preset.setCurrentIndex(walks.preset.findData("DJ"))
    assert walks.key.value() == 100 and walks.preset.currentData() == "DJ"
    # The strip on the left, the options on the right in groups (newspaper columns); the splitter
    # remembered.
    assert walks.splitter.widget(0).isAncestorOf(walks.strip) and walks.splitter.widget(1).isAncestorOf(walks.preset)
    assert walks.groups["Steering"].isAncestorOf(walks.palette_box) and walks.palette_box.isVisibleTo(walks)
    assert walks.groups["Pieces"].isAncestorOf(walks.look_back)
    walks.splitter.setSizes([300, 700])
    walks.splitter.splitterMoved.emit(300, 1)
    app.processEvents()
    sizes = walks.splitter.sizes()
    walks.splitter.setSizes([700, 300])               # changed without saving: restored as saved
    walks._restore()
    app.processEvents()
    assert walks.splitter.sizes() == sizes
    # A natural start and end: from the focused song's beginning to another song's end.
    import time
    emb = walks.chooser.embedding()
    ids = ids_by_label(project, emb)
    w.state.set_focus(ids["quiet_intro"])
    walks.start_from.setCurrentIndex(walks.start_from.findData("beginning"))
    walks.length.setCurrentIndex(walks.length.findData(0))
    walks.end.setCurrentIndex(walks.end.findData("song_end"))
    assert walks.end_song_pair.isVisibleTo(walks)
    walks.end_song.setCurrentIndex(walks.end_song.findData(ids["high"]))
    walks.new_walk()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and (walks.walk is None or not walks.walk.ended or walks._planning):
        app.processEvents()
        time.sleep(0.01)
    walks.pause()
    assert not errors, errors
    ps = walks.walk.plan.pieces
    assert ps[0].track_id == ids["quiet_intro"] and ps[0].start == 0.0
    high = emb.rows(ids["high"])
    assert ps[-1].track_id == ids["high"] and ps[-1].row + ps[-1].beats == high.stop
    walks.end.setCurrentIndex(walks.end.findData("anywhere"))
    assert not walks.end_song_pair.isVisibleTo(walks)
    walks.start_from.setCurrentIndex(walks.start_from.findData("now"))
    # Earlier journey settings: the focused song goes to End.
    QSettings().setValue("walks/journey", "both")
    walks._restore()
    assert walks.journey.currentData() == "waypoints" and walks.end.currentData() == "focus"
    walks.journey.setCurrentIndex(walks.journey.findData("off"))
    walks.end.setCurrentIndex(walks.end.findData("anywhere"))
    # The groove share: an option kept across presets; the walker is made with it.
    assert walks.options().groove == 0.25
    walks.groove.setValue(40)
    walks.preset.setCurrentIndex(walks.preset.findData("DJ"))
    assert walks.options().groove == 0.4 and walks.preset.currentData() == "DJ"
    walker = walks.planner._walker_for(emb, project.tracks(), None, walks.planner.gen, walks.options())
    assert walker.corpus.groove == 0.4
    # A piece's rows name its key once the walker's key track is known.
    from types import SimpleNamespace
    keep_walk = walks.walk
    walks.walk = SimpleNamespace(walker=walker)
    row = int(np.flatnonzero(~emb.silent)[5])
    assert walks._key_text(SimpleNamespace(row=row)) == ""            # not computed: nothing said
    walker.keys()
    assert walks._key_text(SimpleNamespace(row=row)).startswith("Key: ")
    walks.walk = keep_walk
    walks.groove.setValue(25)
    walks.palette_size.setValue(9)
    walks.preset.setCurrentIndex(walks.preset.findData("Drift"))
    assert walks.options().palette_size == 9 and walks.preset.currentData() == "Drift"
    walks.set_options(walks.options())
    assert walks.palette_box.value() == 50 and walks.palette_size.value() == 9
    assert walks.palette_size.specialValueText().startswith("auto (")
    # Song walks: the Form group; a form turns the palette on; planned whole, parts in the strip;
    # a part re-rolled; the recipe saved and loaded back as a song walk.
    from hz441.gui.walks_panel import PART_COL
    from hz441.song import SongWalk

    def wait_planned():
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and walks._planning:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        walks.pause()

    assert walks.groups["Form"].isAncestorOf(walks.form) and not walks.form_text_row.isVisibleTo(walks)
    w.state.set_focus(ids["low"])
    walks.start_from.setCurrentIndex(walks.start_from.findData("focus"))
    walks.palette_box.setValue(0)
    walks.form.setCurrentIndex(walks.form.findData("Flexible"))
    assert walks.palette_box.value() == 100 and walks.form_text.text() == "A B x x C x x x"
    assert walks.form_text_row.isVisibleTo(walks) and walks.form_text.isReadOnly() and not walks.length.isEnabled()
    walks.form.setCurrentIndex(walks.form.findData("custom"))
    assert not walks.form_text.isReadOnly()
    walks.form_text.setText("A x8")
    walks._on_form_text()
    assert "x" in walks.status.text() and walks.form_text.styleSheet()
    walks.new_walk()
    assert walks.status.text().startswith("The form cannot be read") and not walks._planning
    walks.form_text.setText("A6 B6 x C6 x")
    walks._on_form_text()
    assert not walks.form_text.styleSheet()
    assert QSettings().value("walks/custom_form") == "A6 B6 x C6 x"
    walks.preset.setCurrentIndex(walks.preset.findData("Wander"))
    walks.new_walk()
    wait_planned()
    assert not errors, errors
    song = walks.walk
    assert isinstance(song, SongWalk) and song.order[:2] == ["A", "B"] and walks._limit() == 0
    assert not walks.strip.isColumnHidden(PART_COL) and walks.strip.rowCount() == len(song.plan.pieces)
    assert walks.strip.item(0, PART_COL).text() == "A1"
    assert walks.status.text().startswith("Song walk in") and "fading out" in walks.status.text()
    b_row = next(k for k, p in enumerate(song.plan.pieces) if p.part == "B1")
    walks.reroll_part("B")
    wait_planned()
    assert not errors, errors
    again = walks.walk
    assert again is not song and again.rerolls == 1 and again.plan.pieces[:b_row] == song.plan.pieces[:b_row]
    recipe = str(project.data_dir.parent / "song.walk.json")
    walks.save_recipe(recipe)
    assert json.load(open(recipe))["song"]["form"] == "A6 B6 x C6 x"
    walks.form.setCurrentIndex(walks.form.findData("free"))
    walks.load_recipe(recipe)
    walks.pause()
    assert not errors, errors
    loaded = walks.walk
    assert isinstance(loaded, SongWalk) and loaded.order == again.order and walks.form.currentData() == "custom"
    assert walks.form_text.text() == "A6 B6 x C6 x" and walks.strip.rowCount() == len(again.plan.pieces)
    # The walk in Timelines: published by the Walks panel, drawn on its own clock, its own tracks;
    # the playhead follows the walk, a click seeks it.
    assert len(w.state.walk_pieces) == len(loaded.plan.pieces)
    tl = w.docking.docks["timelines"].widget()
    song_tracks = tl.keys()
    tl.mode.setCurrentIndex(tl.mode.findData("walk"))
    app.processEvents()
    assert tl.keys()[:3] == ["walk:songs", "walk:parts", "walk:junction"] and tl.list_box.isVisibleTo(tl)
    assert len(tl.plots) == len(tl.keys()) and tl.title.text().startswith("Song walk")
    assert tl.duration == pytest.approx(loaded.length)
    tl._add_track("walk:palette")
    assert QSettings().value("timelines/walk_tracks")[-1] == "walk:palette"
    walks.seek(loaded.length / 2)
    app.processEvents()
    assert w.state.walk_time == pytest.approx(loaded.length / 2)
    assert tl.playheads[0].isVisible() and tl.playheads[0].value() == pytest.approx(loaded.length / 2)
    text = tl._describe_x(loaded.length / 2, 0.5)
    assert "piece" in text and any(p.part in text for p in loaded.plan.pieces)
    tl._seek_at(1.0, 0.5)
    app.processEvents()
    assert w.state.walk_time == pytest.approx(1.0)
    walks.pause()
    # Per frame: every piece analysed on its own (excerpts), redrawn as they come.
    tl.resolution.setCurrentIndex(tl.resolution.findData("frame"))
    app.processEvents()
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and "analysing" in tl.info.text():
        app.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        app.processEvents()
    assert "per frame" in tl.info.text() and "analysing" not in tl.info.text(), tl.info.text()
    assert not errors, errors
    tl.resolution.setCurrentIndex(tl.resolution.findData("beat"))
    tl.mode.setCurrentIndex(tl.mode.findData("song"))     # each mode keeps its own tracks
    assert tl.keys() == song_tracks
    tl.mode.setCurrentIndex(tl.mode.findData("walk"))
    assert tl.keys()[-1] == "walk:palette"
    walks.form.setCurrentIndex(walks.form.findData("free"))
    walks.new_walk()
    wait_planned()
    assert not isinstance(walks.walk, SongWalk) and walks.strip.isColumnHidden(PART_COL)
    walks.pause()
    for _ in range(5):
        app.processEvents()
    assert tl.title.text().startswith("Walk ·")                # redrawn for the new walk
    walks._clear()
    app.processEvents()
    assert tl.title.text().startswith("No walk") and not tl.plots
    tl.mode.setCurrentIndex(tl.mode.findData("song"))

    view = w.docking.docks["view1"].widget()
    w.state.set_markers((0, [5, 9]))
    app.processEvents()
    assert view.markers.visible
    view.passages_check.setChecked(False)
    assert not view.markers.visible
    view.passages_check.setChecked(True)
    assert view.markers.visible

    w.state.set_shown(list(project.tracks())[:2])                # Time in song: a 0–100 % colour bar
    view.color_mode.setCurrentIndex(view.color_mode.findData("track"))
    app.processEvents()
    assert not view.colorbar.isVisibleTo(view) and not hasattr(view, "ends_check")
    view.color_mode.setCurrentIndex(view.color_mode.findData("time"))
    app.processEvents()
    bar = view.colorbar
    assert bar.isVisibleTo(view) and (bar._lo, bar._hi) == (0.0, 1.0) and bar._fmt(0.5) == "50%"
    trajs = list(view._track_objs.values())
    assert trajs
    for tr in trajs:                                             # coloured by the share of the song's time
        share = tr.times / tr.duration
        expect = view._viridis.map(share, mode="float").astype(np.float32)
        assert np.allclose(tr.rgba, expect, atol=1e-5) and tr.rgba[0, 1] < tr.rgba[-1, 1]
    view.color_mode.setCurrentIndex(view.color_mode.findData("state"))
    app.processEvents()
    assert not view.colorbar.isVisibleTo(view)
    # Lines: on, around the playhead or off, all faint, a dot at each beat; a hovered path drawn whole
    # and solid.
    from hz441.gui.space_view import DOT_WIDER, HOVER, LINE_LOOK
    assert [view.lines.itemData(i) for i in range(view.lines.count())] == ["on", "window", "off"]
    view.lines.setCurrentIndex(view.lines.findData("window"))
    view.others.setCurrentIndex(view.others.findData("seconds"))
    app.processEvents()
    tids = list(view._track_objs)
    w.state.set_current_track(tids[0], 1.0)
    app.processEvents()
    lead, other = view._track_objs[tids[0]], view._track_objs[tids[1]]
    assert lead.key[0] == LINE_LOOK[0] and other.key[0] == LINE_LOOK[1]
    assert abs(lead.line.material.thickness - LINE_LOOK[0][0]) < 1e-6
    alpha = lead.line.geometry.colors.data[:, 3]
    assert alpha.max() <= LINE_LOOK[0][1] + 1e-6
    assert not np.isfinite(lead.line.geometry.positions.data[:, 0]).all()     # only a stretch
    dots = lead.dots.geometry                                                    # the beats, standing out
    assert np.array_equal(dots.positions.data, lead.line.geometry.positions.data, equal_nan=True)
    shown = alpha > 0
    assert (dots.colors.data[shown, 3] > alpha[shown]).all() and (dots.colors.data[~shown, 3] == 0).all()
    assert abs(lead.dots.material.size - (LINE_LOOK[0][0] + DOT_WIDER)) < 1e-6
    stretch = np.isfinite(other.line.geometry.positions.data[:, 0])
    assert 0 < stretch.sum() < len(other.x)                                     # same time: a stretch
    view._set_hover(tids[1])                       # hovered around the playhead: its stretch, solid
    assert other.key[0] == HOVER and abs(other.line.material.thickness - HOVER[0]) < 1e-6
    pos = other.line.geometry.positions.data
    assert np.array_equal(np.isfinite(pos[:, 0]), stretch)
    assert other.line.geometry.colors.data[stretch, 3].max() > LINE_LOOK[1][1]
    assert abs(other.dots.material.size - (HOVER[0] + DOT_WIDER)) < 1e-6
    view._set_hover(None)
    assert other.key[0] == LINE_LOOK[1]
    view.others.setCurrentIndex(view.others.findData("off"))                    # others: off
    app.processEvents()
    lead, other = view._track_objs[tids[0]], view._track_objs[tids[1]]
    assert not np.isfinite(other.line.geometry.positions.data).any()
    assert 0 < np.isfinite(lead.line.geometry.positions.data[:, 0]).sum() < len(lead.x)
    view.others.setCurrentIndex(view.others.findData("whole"))
    view._set_hover(tids[1])                       # others whole: hovered, the whole path, solid
    assert view._track_objs[tids[1]].key == (HOVER, 0, len(view._track_objs[tids[1]].x))
    view._set_hover(None)
    # A click plays the beat alone; a second click on the same song soon after plays on from the first.
    asked = []
    w.state.excerptsRequested.connect(lambda ex, key: asked.append(("beat", ex, key)))
    w.state.seekRequested.connect(lambda tid, t: asked.append(("on", tid, t)))
    emb = view.emb
    row = emb.rows(tids[1]).start + 3
    view._last_click = None
    view._click_beat((tids[1], float(emb.times[row]), row))
    assert asked == [("beat", [(tids[1], float(emb.times[row]), float(emb.times[row]) + float(emb.durations[row]))], None)]
    view._click_beat((tids[1], float(emb.times[row + 1]), row + 1))
    assert asked[-1] == ("on", tids[1], float(emb.times[row]))
    view._click_beat((tids[1], float(emb.times[row]), row))                     # a third: a beat again
    assert asked[-1][0] == "beat"
    view._last_click = (view._last_click[0] - 10.0,) + view._last_click[1:]     # long after: a beat again
    view._click_beat((tids[1], float(emb.times[row]), row))
    assert asked[-1][0] == "beat" and sum(a[0] == "on" for a in asked) == 1
    view.lines.setCurrentIndex(view.lines.findData("on"))                       # whole paths, faint
    app.processEvents()
    assert not view.others.isVisibleTo(view)
    for tr in view._track_objs.values():
        assert tr.key[1:] == (0, len(tr.x)) and tr.key[0] in LINE_LOOK
        assert np.array_equal(np.isfinite(tr.line.geometry.positions.data[:, 0]), np.isfinite(tr.x[:, 0]))
    view.lines.setCurrentIndex(view.lines.findData("off"))
    app.processEvents()
    assert all(tr.line is None and tr.dots is None for tr in view._track_objs.values())
    assert not errors, errors
    w.close()


def test_walk_strip_song_column_fits_its_names():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QHeaderView, QTableWidget, QTableWidgetItem

    from hz441.gui.walks_panel import _FitColumn

    app = QApplication.instance() or QApplication([])
    table = QTableWidget(0, 5)
    table.setHorizontalHeaderLabels(["At", "Song", "From", "Beats", "Junction"])
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
    header.setStretchLastSection(False)
    fit = _FitColumn(table, 1)
    for name in ["Pixies — Debaser", "Nina Simone — Sinnerman (a long live version from somewhere)"]:
        r = table.rowCount()
        table.insertRow(r)
        for c, text in enumerate(["0:00", name, "1:23", "16", "0.42"]):
            table.setItem(r, c, QTableWidgetItem(text))
    fit.update()
    need = table.sizeHintForColumn(1)

    table.resize(1600, 300)
    table.show()
    app.processEvents()
    assert header.sectionSize(1) == need                      # wide: the names whole, the rest beside them
    assert header.sectionPosition(4) + header.sectionSize(4) < table.viewport().width() - 400

    table.resize(300, 300)
    app.processEvents()
    assert header.sectionSize(1) < need                       # narrow: names elided, every column shown
    assert header.sectionPosition(4) + header.sectionSize(4) <= table.viewport().width()
    table.close()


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


def test_data_folder_and_recipe_marker(tmp_path, monkeypatch):
    from hz441.config import default_data_dir
    from hz441.walk import recipe_options

    monkeypatch.delenv("HZ441_DATA", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert default_data_dir() == tmp_path / "441hz"
    monkeypatch.setenv("HZ441_DATA", str(tmp_path / "elsewhere"))
    assert default_data_dir() == tmp_path / "elsewhere"
    with pytest.raises(ValueError):
        recipe_options({"pitchexplorer": "walk", "options": {}})
    assert recipe_options({"441hz": "walk", "options": {}}) is not None


def test_selection_without_songs_can_be_deleted(project, tmp_path, monkeypatch):
    """A selection whose folder is gone has no spaces, so it never becomes current: choosing it offers
    to delete it instead of only saying it has no songs. The dialogs used on the way are deleted
    afterwards: kept as hidden children of the window, they were destroyed at exit by PySide in no
    particular order, which crashed now and then."""
    import sys

    import shiboken6

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, QSettings
    from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

    from hz441.gui.app import MainWindow
    from hz441.gui.dialogs import SelectionDialog

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    gone = project.library.add_selection("Gone", "folders", {"folders": [str(tmp_path / "deleted")]})
    w = MainWindow(project)
    app.processEvents()
    assert w.sel_box.findData(gone) >= 0 and not project.selection_ids(gone)

    def click(box):
        next(b for b in box.buttons() if b.text() == "Delete selection").click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", click)
    monkeypatch.setattr(SelectionDialog, "exec", lambda self: 0)       # cancelled
    w._new_selection()
    w._edit_selection(gone)
    w.sel_box.activated.emit(w.sel_box.findData(gone))
    app.processEvents()
    assert project.selection(gone) is None and w.sel_box.findData(gone) < 0
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not w.findChildren(QDialog)
    assert not errors, errors
    w.close()
    shiboken6.delete(w)                                                  # as run() does at exit
    assert not shiboken6.isValid(w)


def test_controls_remembered_between_sessions(project):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()

    def open_window():
        w = MainWindow(project)
        for _ in range(10):
            app.processEvents()
        d = {k: w.docking.docks[k].widget() for k in ("view1", "timelines", "song", "states", "across", "audition")}
        return w, d

    w, d = open_window()
    view, across = d["view1"], d["across"]
    view.state_map.setChecked(True)
    view.links.setValue(5)
    view.color_mode.setCurrentIndex(view.color_mode.findData("time"))
    view.cloud_check.setChecked(False)
    view.cloud_size.setValue(50_000)
    view.cloud_from.setCurrentIndex(view.cloud_from.findData("selected"))
    view.hide_silence.setChecked(False)
    view.similar_check.setChecked(False)
    view.follow.setChecked(True)
    d["timelines"].window.setValue(45)
    d["song"].kernel.setValue(20)
    d["states"].songs.setCurrentIndex(1)
    d["states"].scope.setCurrentIndex(1)
    across.setCurrentIndex(2)
    across.passages.k.setValue(30)
    across.passages.per_track.setValue(4)
    across.passages.same_song.setChecked(True)
    across.compare.show_path.setChecked(False)
    across.songs.k.setValue(40)
    d["audition"].mode.setCurrentIndex(d["audition"].mode.findData("sequence"))
    d["audition"].seq.setValue(12)
    d["audition"].match.setChecked(False)
    w.transport.volume.setValue(55)
    w.close()
    del w, d, view, across

    w, d = open_window()
    view, across, audition = d["view1"], d["across"], d["audition"]
    assert view.state_map.isChecked() and view.links.value() == 5
    assert view.color_mode.currentData() == "time" and view._mode() == "time"
    assert not view.cloud_check.isChecked() and view.cloud_size.value() == 50_000
    assert view.cloud_from.currentData() == "selected"
    assert not view.hide_silence.isChecked() and not view.similar_check.isChecked() and view.follow.isChecked()
    assert d["timelines"].window.value() == 45 and d["song"].kernel.value() == 20
    assert d["states"].songs.currentData() == "all" and d["states"].scope.currentData() == "song"
    assert across.currentIndex() == 2 and across.passages.k.value() == 30 and across.passages.per_track.value() == 4
    assert across.passages.same_song.isChecked() and across.songs.k.value() == 40
    assert not across.compare.show_path.isChecked() and not across.compare.path.isVisible()
    assert audition.mode.currentData() == "sequence" and audition.mixer.mode == "sequence"
    assert audition.mixer.seq_seconds == 12 and not audition.mixer.match
    assert w.transport.volume.value() == 55 and abs(w.player.volume - 0.55) < 1e-9
    w.close()
    QSettings().clear()



def test_3d_rotation_trackball_or_orbit(project):
    """View → 3D rotation: trackball by default, orbit on demand, switched in every open 3D scene
    at once and remembered; orbit keeps Z up and levels the camera when chosen."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pylinalg as la
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow
    from hz441.gui.scene3d import rotation

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    view = w.docking.docks["view1"].widget()
    surface = w.docking.docks["surface"].widget()
    turnings = [view.controller, surface.controller]
    assert rotation() == "trackball" and w.rotation_actions["trackball"].isChecked()
    assert all(t.mode == "trackball" and t.active.enabled and not t._all["orbit"].enabled for t in turnings)

    def roll(camera):                        # height of the camera's right-hand direction
        return abs(la.vec_transform_quat((1, 0, 0), camera.world.rotation)[2])

    def centred(camera, target):             # same distance from the target, still looking at it
        pos = np.asarray(camera.world.position)
        ahead = la.vec_transform_quat((0, 0, -1), camera.world.rotation)
        to = np.asarray(target) - pos
        return abs(np.linalg.norm(to) - dist) < 1e-4 and np.dot(ahead, to / np.linalg.norm(to)) > 1 - 1e-6

    t = view.controller
    t.target = (0.1, 0.2, 0.0)
    dist = np.linalg.norm(np.asarray(view.camera.world.position) - (0.1, 0.2, 0.0))
    for _ in range(3):
        t.active.rotate((0.4, 0.3), (0, 0, 400, 300))
        assert centred(view.camera, (0.1, 0.2, 0.0))   # turns about the scene's centre
    assert roll(view.camera) > 0.05          # the trackball rolls the scene over

    w.rotation_actions["orbit"].trigger()
    assert QSettings().value("view/rotation3d") == "orbit"
    assert all(x.mode == "orbit" and x.active.enabled and not x._all["trackball"].enabled for x in turnings)
    assert tuple(t.target) == (0.1, 0.2, 0.0) and roll(view.camera) < 1e-6   # levelled, same target
    for _ in range(3):
        t.active.rotate((0.4, 0.3), (0, 0, 400, 300))
        assert centred(view.camera, (0.1, 0.2, 0.0))
    assert roll(view.camera) < 1e-6          # orbiting keeps Z up
    w.close(); shiboken6.delete(w); del w, view, surface, turnings, t

    w = MainWindow(project)                  # remembered
    assert w.rotation_actions["orbit"].isChecked()
    assert w.docking.docks["view1"].widget().controller.mode == "orbit"
    w.close(); shiboken6.delete(w); del w
    QSettings().clear()


def test_map_point_size(project):
    """The Map's point size: Auto (0.6 × the median gap to the nearest point on screen, 3–8 px) or a size
    chosen; checked songs larger; zooming in grows automatic points; remembered."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow
    from hz441.gui.map_panel import POINT_SIZES, auto_point_size

    grid = np.stack(np.meshgrid(np.arange(10.0), np.arange(10.0)), -1).reshape(-1, 2)
    assert auto_point_size(grid * 10) == 6.0                          # gaps of 10 px → 6 px
    assert auto_point_size(grid * 100) == POINT_SIZES[1]              # sparse: at most 8
    assert auto_point_size(grid) == POINT_SIZES[0]                    # crowded: at least 3
    assert auto_point_size(np.zeros((1, 2))) == POINT_SIZES[1]

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.resize(1400, 900)
    w.show()
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    m = w.map_panel
    m._refresh()
    for _ in range(10):
        app.processEvents()
    assert m._auto() and m.size_box.text() == "Auto"
    sizes = m.scatter.data["size"]
    assert len(sizes) == len(m.ids) and POINT_SIZES[0] <= sizes.min() <= sizes.max() <= POINT_SIZES[1]

    m.size_box.setValue(5)                                             # chosen
    assert set(m.scatter.data["size"]) == {5.0}
    w.state.set_shown([int(m.ids[0])])
    app.processEvents()
    assert sorted(set(m.scatter.data["size"])) == [5.0, 8.0]           # the checked song 3 px larger

    m.size_box.setValue(1)                                             # Auto again
    m._auto_size = m._drawn_size = 3.0
    vb = m.plot.getViewBox()
    (x0, x1), (y0, y1) = vb.viewRange()
    cx, cy = m.pos[1]
    vb.setRange(xRange=(cx - (x1 - x0) / 200, cx + (x1 - x0) / 200),
                yRange=(cy - (y1 - y0) / 200, cy + (y1 - y0) / 200), padding=0)
    m._resize_points()                                                 # what the zoom's timer calls
    assert m._drawn_size == POINT_SIZES[1]                             # zoomed in: one point, full size
    m.size_box.setValue(7)
    w.close(); shiboken6.delete(w); del w, m, vb

    w = MainWindow(project)
    assert w.map_panel.size_box.value() == 7
    w.close(); shiboken6.delete(w); del w
    QSettings().clear()


def test_statistics_panel(project, monkeypatch, tmp_path):
    """The Statistics panel: a row per song of the space with the home key and every statistic,
    sortable, clicking focuses and double-clicking plays, the checked songs alone, the Distribution
    view (the comparison behind, the focused song's line), right-click check and CSV export;
    computed only while visible; its choices remembered."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    import shiboken6
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.song_stats import KEYS, STATS
    from hz441.gui import stats_panel
    from hz441.gui.app import MainWindow
    from hz441.gui.stats_panel import FIXED, StatsModel, histogram_edges

    assert list(histogram_edges(np.array([1.0, 2, 2, 4]), whole=True)) == [0.5, 1.5, 2.5, 3.5, 4.5]
    assert len(histogram_edges(np.linspace(0, 1, 100))) == stats_panel.BINS + 1

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.resize(1400, 900)
    w.show()
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    p = w.stats_panel
    assert p.stats is None or not p.isVisible()                       # pinned away: nothing computed
    w.docking.docks["stats"].toggleView(True)
    for _ in range(10):
        app.processEvents()
    if p.stats is None:
        p._refresh()
    ids = list(w.state.embedding.track_ids)
    assert p.stats is not None and p.model.rowCount() == len(ids)
    assert p.model.columnCount() == len(FIXED) + len(STATS)
    assert "Key:" in p.model.headerData(len(FIXED), Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
    dur = len(FIXED) + KEYS.index("duration")
    p.table.sortByColumn(dur, Qt.SortOrder.DescendingOrder)
    durations = [p.proxy.data(p.proxy.index(r, dur), StatsModel.SORT) for r in range(p.proxy.rowCount())]
    assert durations == sorted(durations, reverse=True)

    seeks = []
    w.state.seekRequested.connect(lambda t, s: seeks.append((t, s)))
    first = p._tid(p.proxy.index(0, 0))
    p._on_click(p.proxy.index(0, 0))
    assert w.state.focus == first and not seeks
    p._on_double(p.proxy.index(0, 0))
    assert seeks == [(first, 0.0)]

    p._on_header(dur)                                                  # a column clicked: shown in the view
    assert p.statistic.currentData() == "duration"
    items = p.dist.getPlotItem().items
    assert any(isinstance(i, pg.BarGraphItem) for i in items)
    assert not any(isinstance(i, pg.PlotDataItem) for i in items)      # all songs: nothing to compare with
    assert any(isinstance(i, pg.InfiniteLine) and i.pen.color().name() == "#ffd75e" for i in items)
    assert "median" in p.dist_text.text()

    w.state.set_shown(ids[:2])                                         # the checked songs alone
    p.pool.pool.setCurrentIndex(p.pool.pool.findData("checked"))
    for _ in range(5):
        app.processEvents()
    assert p.model.rowCount() == 2
    assert any(isinstance(i, pg.PlotDataItem) for i in p.dist.getPlotItem().items)   # all music behind
    assert "all music" in p.dist_text.text()

    def view(name):
        p.view_buttons.button(stats_panel.VIEWS.index(name)).click()
        app.processEvents()
        return p.texts[stats_panel.VIEWS.index(name)].text()

    w.state.set_focus(ids[0])
    assert p.grouping.isHidden() and not p.statistic.isHidden()
    text = view("Groups")                                              # one artist per song here: none of 3
    assert not p.grouping.isHidden() and "no artist" in text
    p.grouping.setCurrentIndex(p.grouping.findData("decade"))
    assert "Tempo" in view("Groups") or "decade" in p.groups_text.text()
    text = view("Keys")
    assert p.statistic.isHidden()
    homes = p.stats.homes[p.model.rows]
    if (homes >= 0).any():
        wedges = [i for i in p.keys_plot.getPlotItem().items if isinstance(i, stats_panel.QGraphicsPolygonItem)]
        assert "Home keys" in text and wedges
    text = view("Sections")
    offsets, lengths = p._pooled_of(p.model.rows)
    assert (f"{len(lengths)} sections" in text) if len(lengths) else "No sections" in text
    text = view("Profile")
    assert "most apart in" in text
    ticks = p.profile_plot.getAxis("left")._tickLevels[0]
    assert 6 <= len(ticks) <= len(STATS)
    p.compare.setCurrentIndex(p.compare.findData("none"))
    assert "Nothing" in p.profile_text.text()
    view("Distribution")
    assert not any(isinstance(i, pg.PlotDataItem) for i in p.dist.getPlotItem().items)
    text = p.table_text()
    assert text.count("\n") == 3 and text.startswith("Artist,Title,Home key,")
    assert p.table_text([ids[0]]).count("\n") == 2

    out = tmp_path / "s.csv"
    monkeypatch.setattr(stats_panel.QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    p._export()
    assert out.read_text().count("\n") == 3
    p.table.sortByColumn(dur, Qt.SortOrder.AscendingOrder)
    w.close(); shiboken6.delete(w); del w, p

    w = MainWindow(project)                                            # remembered
    p = w.stats_panel
    assert p.statistic.currentData() == "duration" and p.compare.currentData() == "none"
    assert p.pool.pool.currentData() == "checked" and p.grouping.currentData() == "decade"
    assert QSettings().value("stats/sort") == f"{dur}:0"
    w.close(); shiboken6.delete(w); del w, p
    QSettings().clear()


def test_song_statistics_in_the_map(project):
    """The Map's Song statistics item (a perspective from the 22 statistics, standardised; missing at
    the middle), the statistics as Axes choices, and the Statistics panel's Show in the Map; the
    statistics computed once and shared."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.song_stats import STATS
    from hz441.analysis.songmap import ITEM_LABELS, perspective_matrix
    from hz441.gui.app import MainWindow

    profiles = project.song_profiles()
    n = len(profiles)
    m = np.random.default_rng(0).normal(size=(n, len(STATS)))
    m[0, 0] = np.nan
    x, cols = perspective_matrix(profiles, ["songstats"], songstats=m)
    assert x.shape == (n, len(STATS)) and np.isfinite(x).all()
    assert cols[0].key == "songstat.clear" and cols[0].item == "songstats" and cols[0].high == "more clear beats"
    assert perspective_matrix(profiles, ["songstats"])[0].shape[1] == 0     # without them: left out
    assert "Song statistics" in ITEM_LABELS["songstats"]

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.resize(1400, 900)
    w.show()
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    mp = w.map_panel
    w.docking.show_beside_views("map")
    for _ in range(10):
        app.processEvents()
    mp._refresh()
    mp._set_items({"songstats"})
    assert [c.item for c in mp.map.columns] == ["songstats"] * len(STATS)
    stats = w.state.cached_song_stats(w.state.embedding)
    assert stats is not None and w.state.song_stats(w.state.embedding) is stats   # computed once, kept

    p = w.stats_panel
    p.statistic.setCurrentIndex(p.statistic.findData("bpm"))
    p.against.setCurrentIndex(p.against.findData("duration"))
    assert not p.to_map.isHidden() or p.view_buttons.checkedId() > 1
    p.to_map.click()
    for _ in range(5):
        app.processEvents()
    assert mp._mode() == "axes" and mp._dims() == 2
    assert [b.currentData() for b in mp.axis_boxes[:2]] == ["songstat.bpm", "songstat.duration"]
    assert mp.axis_boxes[0].currentText() == "Tempo (song statistic)"
    rows = [stats.row(int(t)) for t in mp.ids]
    want = stats.column("bpm")[rows]
    ok = np.isfinite(want)
    assert np.allclose(mp.pos[ok, 0], want[ok])
    w.close(); shiboken6.delete(w); del w, mp, p
    QSettings().clear()


def test_song_statistics_in_a_job(project, monkeypatch):
    """A space too large to compute its statistics at once: the Statistics panel and the Map wait for one
    background job, drawn when it is done; a failed job is asked for again."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    import shiboken6
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.song_stats import STATS
    from hz441.gui.app import MainWindow
    from hz441.gui.state import AppState

    monkeypatch.setattr(AppState, "SONG_STATS_DIRECT", 0)
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.resize(1400, 900)
    w.show()
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    emb = w.state.embedding
    titles = []
    w.jobs.started.connect(titles.append)

    def wait():
        deadline = time.monotonic() + 60
        while w.jobs.busy and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        for _ in range(5):
            app.processEvents()

    # A failed job leaves nothing waiting, so the statistics are asked for again.
    w.state.song_stats_soon(emb, w.jobs, lambda s: None, profiles=project.song_profiles())
    w.state._song_stats_dropped(f"Song statistics of {len(emb.track_ids)} songs (all)")     # as on `failed`
    assert not w.state._song_stats_waiting
    wait()
    w.state._song_stats.clear()
    titles.clear()

    p, mp = w.stats_panel, w.map_panel
    w.docking.show_beside_views("map")
    for _ in range(10):
        app.processEvents()
    mp._refresh()
    titles.clear()
    w.docking.docks["stats"].toggleView(True)        # shown: it asks for them, no events processed yet
    p._refresh()
    assert p.stats is None and "Computing" in p.status.text()
    mp._set_items({"songstats"})
    assert not any(c.item == "songstats" for c in mp.map.columns)    # not yet: left out meanwhile
    wait()
    assert titles == [f"Song statistics of {len(emb.track_ids)} songs (all)"]    # one job for both
    assert p.stats is not None and p.stats is w.state.cached_song_stats(emb)
    assert p.stats.values.shape == (len(emb.track_ids), len(STATS))
    assert [c.item for c in mp.map.columns] == ["songstats"] * len(STATS)
    w.close()
    shiboken6.delete(w)
    QSettings().clear()


def test_map_focus_ticks_its_groups(project):
    """Focusing a song ticks its groups in the Map's list (outlined); unticking one hides its outline;
    focusing another song unticks the first one's unless ticked by hand; focus ticks are not saved;
    clicking the focused song again un-picks it; Undo and Redo of the checked songs."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import shiboken6
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    ids = sorted(t.id for t in project.library.tracks())
    pair = project.library.add_selection("pair", "manual", track_ids=ids[:2])   # two groups: in it or not
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    m = w.map_panel
    m._refresh()
    m.group_box.setCurrentIndex(m.group_box.findData("selection"))
    assert len(m.groups) == 2 and not m.outlined

    def item(name):
        return next(m.legend.item(i) for i in range(m.legend.count())
                    if m.legend.item(i).data(Qt.ItemDataRole.UserRole) == name)

    def group_of(r):
        return next(n for n, rows in m.groups.items() if r in rows)

    rows = {group_of(r): r for r in range(len(m.ids))}
    (g1, r1), (g2, r2) = list(rows.items())[:2]
    m._focus_row(r1)
    assert m.outlined == {g1} and item(g1).checkState() == Qt.CheckState.Checked
    assert len(m.hulls) == 2                                           # its outline and label
    assert "focused song" in item(g1).toolTip()
    assert not str_list_of(QSettings().value(f"map/outlined/{m._grouping()}"))   # not saved

    item(g1).setCheckState(Qt.CheckState.Unchecked)                    # untick: the outline goes
    assert not m.outlined and not m.hulls
    m._on_focus()                                                      # the same focus: stays hidden
    assert not m.outlined and not m.hulls

    item(g1).setCheckState(Qt.CheckState.Checked)                      # ticked by hand: the user's
    m._focus_row(r2)
    assert m.outlined == {g1, g2} and m._by_focus == {g2}
    assert str_list_of(QSettings().value(f"map/outlined/{m._grouping()}")) == [g1]
    m._focus_row(r1)
    assert m.outlined == {g1} and item(g2).checkState() == Qt.CheckState.Unchecked

    # Clicked again, the focused song is un-picked: no focus, its group's tick goes (the user's stays).
    item(g1).setCheckState(Qt.CheckState.Unchecked)
    m._focus_row(r2)
    assert w.state.focus == int(m.ids[r2]) and m._by_focus == {g2}
    m._focus_row(r2)
    assert w.state.focus == -1 and not m.outlined and not m.hulls

    # Undo and Redo of the checked songs (Selections menu), whichever panel changed them.
    assert not w.undo_shown_action.isEnabled()
    a, b = int(m.ids[0]), int(m.ids[1])
    w.state.set_shown([a])
    w.state.set_shown([a, b])
    w.state.set_shown([])                                              # e.g. the Songs panel's None
    assert w.undo_shown_action.isEnabled() and not w.redo_shown_action.isEnabled()
    w.undo_shown_action.trigger()
    assert w.state.shown == [a, b] and w.redo_shown_action.isEnabled()
    w.undo_shown_action.trigger()
    assert w.state.shown == [a]
    w.redo_shown_action.trigger()
    assert w.state.shown == [a, b]
    w.state.set_shown([b])                                             # a new change drops the redo steps
    assert not w.redo_shown_action.isEnabled()
    w.undo_shown_action.trigger()
    w.undo_shown_action.trigger()
    w.undo_shown_action.trigger()
    w.undo_shown_action.trigger()
    assert w.state.shown == [] and not w.undo_shown_action.isEnabled()
    w.close(); shiboken6.delete(w); del w, m
    project.library.delete_selection(pair)
    QSettings().clear()


def str_list_of(value):
    from hz441.gui.layout import str_list
    return str_list(value) if value is not None else []

def test_recurrence_in_the_gui(project, monkeypatch):
    """The Song panel's Recurrence view (its choice remembered, recurrent points in their part's colour,
    the line with links that play) and the Timelines' Repeats and Stays tracks, for a song and a walk."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from types import SimpleNamespace

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    import hz441.analysis.recurrence as RQ
    from hz441.analysis import walk_timeline as WT
    from hz441.analysis.timeline import BEAT_ONLY, SongContext, needs_frames, song_series, track_keys
    from hz441.gui.app import MainWindow
    from hz441.gui.form_strip import FORM_RGBA

    # windowed_track: one value a row, NaN at silent rows; a trajectory too short has none.
    rng = np.random.default_rng(0)
    x = np.tile(rng.normal(size=(16, 3)), (8, 1)) + 0.02 * rng.normal(size=(128, 3))
    audible = np.ones(128, bool)
    audible[60:64] = False
    rep, lam = RQ.windowed_track(x, audible)
    assert rep.shape == lam.shape == (128,) and np.isnan(rep[60:64]).all() and np.nanmin(rep) > 0.3
    assert np.isnan(RQ.windowed_track(x[:40])[0]).all()

    emb = project.load_embedding("all")
    tid = int(emb.track_ids[0])
    assert "repeats" in BEAT_ONLY and not needs_frames("stays")
    assert ("Repeats", "repeats") in dict(track_keys([]))["Current space"]

    def context(t):
        return SongContext(t, emb, lambda name: emb, lambda name: None, project.store)

    s = song_series("repeats", context(tid))
    assert s.kind == "curve" and len(s.values) == len(s.times) == emb.rows(tid).stop - emb.rows(tid).start
    assert np.isnan(s.values).all()                   # the test songs are shorter than a window
    # A walk playing one song three times over: long enough, and its returns repeat.
    dur = float(s.duration)
    pieces = [SimpleNamespace(track_id=tid, start=0.0, length=dur, source_length=0.0, at=k * dur) for k in range(3)]
    walk = WT.walk_series("repeats", pieces, context, emb, cache={})
    stays = WT.walk_series("stays", pieces, context, emb, cache={})
    assert len(walk.values) == 3 * len(s.values) and np.isfinite(walk.values).all() and walk.values.max() > 0.3
    assert np.all((stays.values >= 0) & (stays.values <= 1))

    # The Song panel, with a lower minimum (the test songs have 48 beats).
    monkeypatch.setattr(RQ, "MIN_BEATS", 16)
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    emb = w.state.embedding
    w.state.set_focus(tid)
    song = w.docking.docks["song"].widget()
    song._choose_track(force=True)
    assert song.recurrence is not None and song.ssm_img.isVisible() and not song.rec_img.isVisible()
    assert "repeats" in song.rec_info.text() and "stays" in song.rec_info.text()
    song.matrix.setCurrentIndex(song.matrix.findData("recurrence"))
    assert QSettings().value("song/matrix") == "recurrence"
    assert song.rec_img.isVisible() and not song.ssm_bar.isVisible()
    assert "Recurrence" in song.ssm_plot.getPlotItem().titleLabel.text
    img = song.recurrence_image(emb, tid)
    hit = img[..., 3] > 0
    assert img.dtype == np.uint8 and hit.any() and not hit.all()
    colours = {tuple(c) for c in (FORM_RGBA * 255).astype(np.uint8).tolist()} | {(255, 255, 255, 255)}
    assert {tuple(c) for c in img[hit].tolist()} <= colours          # every point in a part's colour (or white)
    seeks = []
    w.state.seekRequested.connect(lambda t, sec: seeks.append((t, sec)))
    if song.recurrence.longest is not None:
        assert "<a href=" in song.rec_info.text()
        song.rec_info.linkActivated.emit("12.5")
        assert seeks == [(tid, 12.5)]
    song.matrix.setCurrentIndex(song.matrix.findData("similarity"))
    assert song.ssm_img.isVisible() and not song.rec_img.isVisible() and song.ssm_bar.isVisible()
    w.close()
    QSettings().clear()


def test_walks_read_as_songs(project, monkeypatch):
    """A walk's Repeats, Stays and Repeat length in the Walks panel's status line, with percentiles among
    the space's songs once their statistics are computed; none for a walk too short to measure."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.recurrence import Measures
    from hz441.analysis.song_stats import KEYS, SongStats, percentile_among, song_likeness
    from hz441.gui.app import MainWindow

    assert percentile_among(2.0, np.array([1.0, 2.0, 3.0, np.nan])) == 50.0
    assert percentile_among(0.0, np.array([np.nan])) is None
    m = Measures(rep=0.41, lam=0.2, length=9.7, det=0.5)
    assert song_likeness(m) == "repeats 0.41; stays 0.20; repeats last 9.7 beats"
    values = np.full((10, len(KEYS)), np.nan)
    values[:, KEYS.index("repeats")] = np.linspace(0.0, 0.3, 10)        # all below the walk's
    values[:, KEYS.index("stays")] = np.linspace(0.25, 0.7, 10)         # all above
    values[:, KEYS.index("repeat_length")] = np.linspace(4, 12, 10)
    stats = SongStats(np.arange(10), values, np.full(10, -1))
    text = song_likeness(m, stats)
    assert text.startswith("repeats 0.41, more than in 100 % of the songs; stays 0.20, less than in 100 %;")
    assert text.endswith("repeats last 9.7 beats, longer than in 70 %")
    assert song_likeness(Measures(0.0, 0.3, 0.0, 0.0), stats).endswith("; no repeats yet")

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    emb = w.state.embedding
    walks = w.docking.docks["walks"].widget()
    w.state.set_focus(int(emb.track_ids[0]))
    walks.start_from.setCurrentIndex(walks.start_from.findData("focus"))

    def wait(cond):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not cond():
            app.processEvents()
            time.sleep(0.01)

    import hz441.gui.walks_panel as WP

    monkeypatch.setattr(WP, "PLAN_CHUNK", 120.0)      # planned at once past 64 beats, not as it plays
    walks.new_walk()
    wait(lambda: walks.walk is not None and not walks._planning and "Read as a song" in walks.status.text())
    walks.pause()
    assert "Read as a song: repeats" in walks.status.text() and "%" not in walks.status.text()   # no statistics yet
    import hz441.analysis.recurrence as RQ

    monkeypatch.setattr(RQ, "MIN_BEATS", 16)          # the test songs have 48 beats: measured all the same
    w.state.song_stats(emb)
    walks._likeness, walks._likeness_wanted = (None, ""), None
    walks._status_line()
    wait(lambda: "of the songs" in walks.status.text())
    assert "of the songs" in walks.status.text()
    key = walks._likeness_wanted
    walks._likeness_wanted = key = (key[0], -1, key[2])                  # a reading of too few beats
    walks._on_measured(key, None)
    assert walks._likeness == (key, "")
    walks.shutdown()
    w.close()
    QSettings().clear()


def test_song_form_in_the_gui(project):
    """The Song panel's Form strip and the form measures, the Timelines' Form track, the Map's Form
    perspective and statistics, and sections as points (M23)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.analysis.form import song_sections
    from hz441.analysis.songmap import perspective_matrix
    from hz441.analysis.structure import track_structure
    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    emb = w.state.embedding
    sent = []
    w.state.deckRequested.connect(lambda specs, replace: sent.append((specs, replace)))
    tid = max((int(t) for t in emb.track_ids), key=lambda t: len(track_structure(emb, t).parts))
    st = track_structure(emb, tid)
    times = emb.times[emb.rows(tid)]

    # Song panel: the strip, the form and its measures; Shift+click two parts: both on the decks.
    w.state.set_focus(tid)
    song = w.docking.docks["song"].widget()
    song._choose_track(force=True)
    assert song.structure == st and song.form_items and song.form_info.text().startswith(f"form {st.form}")
    assert "repetition" in song.form_info.text()
    if len(st.parts) > 1:
        mid = [float(times[p.start] + 0.01) for p in st.parts[:2]]
        song._pick_part(mid[0])
        assert "picked" in song.form_info.text() and not sent
        song._pick_part(mid[1])
        assert [s.cue for s in sent[-1][0]] == pytest.approx([float(times[p.start]) for p in st.parts[:2]])
        assert sent[-1][1] and all(s.track_id == tid for s in sent[-1][0])

    # Timelines: the Form track (one song: hover names the part), and several songs as rows.
    tl = w.docking.docks["timelines"].widget()
    tl.mode.setCurrentIndex(tl.mode.findData("song"))
    tl._set_tracks(["states", "form"])
    tl.track = tid
    tl._draw()
    assert len(tl.plots) == 2
    assert "part A" in tl._describe_x(float(times[0]) + 0.01, 0.5)

    # The Map: the Form perspective and statistics in the current space.
    m = w.map_panel
    m._refresh()
    assert m.profiles is not None
    x, cols = perspective_matrix(m.profiles, ["form"], form=m._form())
    assert [c.key for c in cols] == ["form.repetition", "form.sounds", "form.parts_per_minute"]
    assert np.isfinite(m._values("form.sounds")).sum() == len(emb.track_ids)
    m._set_items({"form"})
    assert m._x.shape[1] == 3 and m.map is not None
    # Sections as points: one per section of the space's songs, named "Song [B]", playing from its start.
    m.points_box.setCurrentIndex(m.points_box.findData("sections"))
    sec = song_sections(emb, track_ids=m.profiles.track_ids)
    assert len(m.ids) == len(sec) and m._mode() == "map" and m.pos.shape == (len(sec), 2)
    assert m._point_name(0).endswith(f"[{sec.part_name(0)}]") and "part " in m._describe(0)
    assert all(sec.part_name(s)[0] == sec.labels[s] and 1 <= sec.nth[s] <= sec.repeats[s] for s in range(len(sec)))
    seeks = []
    w.state.seekRequested.connect(lambda t, s: seeks.append((t, s)))
    m._play_row(1)
    assert seeks[-1] == (int(sec.track_ids[1]), pytest.approx(float(emb.times[sec.starts[1]])))
    m._focus_row(1)
    assert m._row(int(sec.track_ids[1])) == 1 and m._nearest_rows()[1]
    m.group_box.setCurrentIndex(m.group_box.findData("label"))
    assert set(m.groups) <= {"Part A", "Part B", "Part C"} and sum(map(len, m.groups.values())) == len(sec)
    m._rows_to_decks([0, 1])
    assert [s.cue for s in sent[-1][0]] == pytest.approx([float(emb.times[sec.starts[r]]) for r in (0, 1)])
    m.points_box.setCurrentIndex(m.points_box.findData("roles"))
    assert np.allclose(m._x + sec.points(role=True).mean(axis=0), sec.points(role=True), atol=1e-5)
    m.dims_box.setCurrentIndex(m.dims_box.findData(0))           # the distance matrix of sections
    m.points_box.setCurrentIndex(m.points_box.findData("songs"))
    assert len(m.ids) == len(m.profiles.track_ids) and not m.groups
    m.dims_box.setCurrentIndex(m.dims_box.findData(2))
    w.close()


@LAYOUTS
def test_song_layouts_in_the_map(project, monkeypatch):
    """M25: the Map's neighbour layouts: too few songs → the PCA map with a note; placed at once or in a
    background job (the last picture kept meanwhile for the same points, an empty map for new ones),
    then kept; titled axes, measures in the status line, 3D, sections (no Axes for them), one redraw per
    change of points, the choice and the side column's width remembered."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    import hz441.analysis.songmap as songmap
    import hz441.gui.map_panel as map_panel
    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    m = w.map_panel
    m._refresh()
    n = len(m.ids)
    assert n == 5
    m.layout_box.setCurrentIndex(m.layout_box.findData("tsne"))      # 5 songs: too few
    assert m.map is m._pca_map and "too few songs for t-SNE" in m.status.text()
    assert "neighbours kept" in m.status.text()                       # the PCA map's measures
    assert QSettings().value("map/layout") == "tsne"

    monkeypatch.setattr(songmap, "MIN_POINTS", 4)
    monkeypatch.setattr(map_panel, "MIN_POINTS", 4)
    m._place(keep_view=False)                                          # placed at once (few points)
    assert m.map.title == "t-SNE" and m.map.coords.shape == (n, 3) and not m.map.coords[:, 2].any()
    assert m.quality is not None and "t-SNE map of these 5 songs" in m.status.text()
    assert m.plot.getAxis("bottom").labelText.startswith("t-SNE 1")
    assert not m.map.explained.any()

    def wait():
        deadline = time.monotonic() + 60
        while (m._pending or w.jobs.busy) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()

    # In the background: the same points keep their last picture meanwhile; then the layout, kept: no
    # second job when asked again.
    monkeypatch.setattr(map_panel, "BACKGROUND_POINTS", 0)
    m.layout_box.setCurrentIndex(m.layout_box.findData("umap"))
    assert m.map.title == "t-SNE" and m.stack.currentWidget() is m.plot
    assert "Placing 5 songs by UMAP in the background… The map shows the last picture" in m.status.text()
    wait()
    assert m.map.title == "UMAP" and m.quality is not None and not m._pending
    m.layout_box.setCurrentIndex(m.layout_box.findData("map"))       # its measures: at once, few points
    assert m.map is m._pca_map and m.quality is not None and not w.jobs.busy
    m.layout_box.setCurrentIndex(m.layout_box.findData("umap"))       # from the cache, at once
    assert m.map.title == "UMAP" and not m._pending and not w.jobs.busy
    monkeypatch.setattr(map_panel, "BACKGROUND_POINTS", 300)

    # 3D: a layout of its own, in three dimensions.
    m.dims_box.setCurrentIndex(m.dims_box.findData(3))
    assert m.map.title == "UMAP" and m.map.coords[:, 2].any()
    m.dims_box.setCurrentIndex(m.dims_box.findData(2))

    # Sections: the layouts apply, Axes does not. Changing the points draws once (not the old points
    # again first); placed in the background, the map is empty until the layout arrives.
    drawn = []
    redraw = m._redraw
    m._redraw = lambda *a, keep_view=True: (drawn.append(m._what()), redraw(*a, keep_view=keep_view))
    monkeypatch.setattr(map_panel, "BACKGROUND_POINTS", 0)
    m.points_box.setCurrentIndex(m.points_box.findData("sections"))
    axes = m.layout_box.model().item(m.layout_box.findData("axes"))
    assert not axes.isEnabled() and m.layout_box.parentWidget().isVisibleTo(m)
    if len(m.ids) >= 4:
        assert m.stack.currentWidget() is m.waiting and drawn == []
        assert m.status.text() == f"Placing {len(m.ids)} sections by UMAP in the background…"
        m._restyle()                                                   # other redraws keep it empty
        m._redraw(keep_view=True)
        assert m.stack.currentWidget() is m.waiting
        wait()
        assert m.stack.currentWidget() is m.plot and drawn[-1] == "sections"
        assert m.map.title == "UMAP" and m.map.coords.shape[0] == len(m.ids) and "by UMAP" in m.status.text()
    monkeypatch.setattr(map_panel, "BACKGROUND_POINTS", 300)
    drawn.clear()
    m.points_box.setCurrentIndex(m.points_box.findData("songs"))
    assert drawn == ["songs"] and m.map.title == "UMAP"
    m._redraw = redraw
    assert axes.isEnabled()
    m.layout_box.setCurrentIndex(m.layout_box.findData("axes"))
    assert m._mode() == "axes" and m.map is m._pca_map

    # The side column (groups, nearest songs) takes the width it is given, remembered.
    m.split.setSizes([500, 300])
    m.split.splitterMoved.emit(500, 1)
    assert QSettings().value("map/split") is not None
    w.close()


def test_walk_stop(project, monkeypatch):
    """Stop ends the walk: nothing planned, played or drawn, and the song it made current released (so
    the 3D views stop drawing its trajectory), unless something else has played since."""
    import sys
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    w = MainWindow(project)
    for _ in range(10):
        app.processEvents()
    w.state.load_embedding("all")
    emb = w.state.embedding
    walks = w.docking.docks["walks"].widget()
    assert walks.stop_button.parent() is walks.play_button.parent()

    def started(start):
        walks.new_walk(start=start)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and (walks.walk is None or walks._planning):
            app.processEvents()
            time.sleep(0.01)
        walks.pause()
        walks.seek(1.0)                            # a piece sounds: its song is the current one
        app.processEvents()
        assert walks.walk is not None and w.state.walk and w.state.walk_index >= 0

    tid = int(emb.track_ids[0])
    started((tid, 2.0))                            # as a Ctrl+click in a 3D view starts one
    song = w.state.current_track
    assert song == walks.walk.plan.piece_at(1.0).track_id
    walks.stop_button.click()
    app.processEvents()
    assert walks.walk is None and not walks.playing and not walks._planning
    assert w.state.walk == [] and w.state.walk_index == -1 and w.state.walk_pieces == []
    assert w.state.current_track == -1             # its trajectory is no longer drawn
    assert not walks.save_action.isEnabled() and "Stopped" in walks.status.text()
    walks.stop()                                   # again, with nothing to stop: harmless
    # Something else played since: the song is no longer the walk's to release.
    started((tid, 2.0))
    song = w.state.current_track
    w.state.soundStarted.emit("player")
    walks.stop()
    assert w.state.current_track == song and w.state.walk == []
    # Stopped while still planning: the plan is dropped (the planner's one thread idle again after it).
    walks.new_walk(start=(tid, 2.0))
    walks.stop()
    walks.planner._pool.submit(lambda: None).result(timeout=60)
    for _ in range(5):
        app.processEvents()
    assert walks.walk is None and w.state.walk == []
    assert not errors, errors
    w.close()
    QSettings().clear()

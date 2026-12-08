import numpy as np
import pytest
import soundfile as sf

from pitchexplorer import FeatureConfig, Project
from pitchexplorer.analysis import (PassageIndex, novelty, run_lengths, self_similarity, similar_songs,
                                    state_histogram, transition_matrix)
from pitchexplorer.features import extract_features
from pitchexplorer.features.extract import segment_boundaries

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


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("lib")
    music = root / "music"
    music.mkdir()
    songs = {
        "low.wav": tone_song([110, 165, 220], seed=1),
        "high.wav": tone_song([880, 1320, 990], seed=2),
        "mixed.wav": tone_song([220, 880, 330], seed=3),
    }
    for name, x in songs.items():
        sf.write(music / name, x, SR)
    sf.write(music / "low_copy.flac", songs["low.wav"], SR)
    (music / "notes.txt").write_text("not audio")

    p = Project(root / "data")
    result = p.scan([music])
    assert result.added == 4
    ok, err = p.extract(workers=2)
    assert (ok, err) == (4, 0)
    p.fit("all", n_components=8, n_states=6, per_track=100)
    return p


def test_rescan_is_incremental(project):
    music = next(iter(project.tracks().values())).path
    result = project.scan([music.rsplit("/", 1)[0]])
    assert result.added == 0 and result.unchanged == 4
    assert project.library.pending(project.cfg.key) == []


def test_embedding_layout(project):
    emb = project.load_embedding("all")
    assert len(emb.track_ids) == 4
    assert emb.offsets[-1] == emb.n_segments == len(emb.times) == len(emb.states)
    assert emb.coords.shape[1] == 8
    for tid in emb.track_ids:
        times = emb.track_times(tid)
        assert np.all(np.diff(times) > 0)
        assert emb.segment_at(tid, times[3] + 0.01) == emb.rows(tid).start + 3


def test_duplicate_is_nearest_match(project):
    emb = project.load_embedding("all")
    ids = {project.label(t): int(t) for t in emb.track_ids}
    index = PassageIndex(emb, n_dims=8, context=4)
    best = index.query(ids["low"], time=10.0, k=3)[0]
    assert best.track_id == ids["low_copy"]
    assert best.distance < 0.05  # FLAC copy is 16-bit quantised, so not exactly zero
    assert best.time == pytest.approx(10.0, abs=0.6)


def test_state_statistics(project):
    emb = project.load_embedding("all")
    ids = {project.label(t): int(t) for t in emb.track_ids}
    h = state_histogram(emb, ids["low"])
    assert h.sum() == pytest.approx(1.0)
    t = transition_matrix(emb)
    rows = t.sum(axis=1)
    assert np.all((np.isclose(rows, 1.0)) | (rows == 0))
    assert similar_songs(emb, ids["low"], k=1)[0][0] == ids["low_copy"]

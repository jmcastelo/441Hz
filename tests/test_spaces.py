"""Spaces: fitting, weights, components, states, layouts, context spaces, axes."""

import dataclasses
import json
import os

import numpy as np
import pytest

from hz441.analysis import PassageIndex, run_lengths, similar_songs, state_histogram, transition_matrix
from hz441.embedding import MEASURES, SCALARS, STANDARD_SPACES, fit_layouts, fit_states, suggest_n_states
from hz441.embedding.measures import PERCUSSIVE, space_weights

from helpers import LAYOUTS, ids_by_label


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

    def switches():                 # between consecutive audible beats of a song
        t = np.arange(emb.n_segments - 1)
        t = t[~np.isin(t + 1, emb.offsets) & ~emb.silent[:-1] & ~emb.silent[1:]]
        return int((emb.states[t] != emb.states[t + 1]).sum())

    # The same mixture without the stickiness: its likeliest path can then only switch as often or more.
    fit_states(emb, n_states=6, method="gmm", sample=5000)
    plain = switches()
    fit_states(emb, n_states=6, method="hmm", sample=5000, p_stay=0.95)
    active = ~emb.silent
    assert (emb.states[active] >= 0).all() and (emb.states[~active] == -1).all()
    t = emb.state_transitions
    assert t.shape == (6, 6)
    rows = t.sum(axis=1)
    assert np.all(np.isclose(rows, 1.0, atol=1e-4) | (rows == 0)) and np.allclose(np.diag(t), 0)
    assert ((emb.state_confidence[active] > 0) & (emb.state_confidence[active] <= 1)).all()
    assert switches() <= plain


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


def test_state_tables(project):
    from hz441.analysis import (longest_run, state_profiles, state_shares,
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

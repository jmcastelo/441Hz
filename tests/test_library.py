"""The library: sources, scans, tags, selections, playlists, the data folder."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hz441 import Project
from hz441.embedding import STANDARD_SPACES

from helpers import SR, tone_song, wait


def test_rescan_is_incremental(project):
    result = project.scan()
    assert result.added == 0 and result.unchanged == 5 and not result.changed
    assert project.library.pending(project.cfg.key) == []
    assert project.stale_spaces() == []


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
    assert result.unchanged == 1 and not result.changed
    assert lib.tracks()[0].year == 1988


def test_tags_guessed_from_the_path(tmp_path):
    import sqlite3

    import mutagen
    from hz441.library import Library
    from hz441.music_files import fill_from_path, path_tags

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
    sf.write(folder / "05 Tagged.flac", tone_song([220, 330], seconds_each=1.0, seed=1), SR)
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


def test_files_are_found_in_name_order(tmp_path, monkeypatch):
    """Songs are numbered in the same order on every computer, whatever order the disk lists them in."""
    from hz441 import music_files

    for name in ("b/2.wav", "b/1.flac", "a/z.mp3", "a/c/3.wav", "0.wav", "notes.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    walk = os.walk

    def listed_backwards(top):
        for dirpath, dirnames, filenames in walk(top):
            dirnames.sort(reverse=True)
            yield dirpath, dirnames, sorted(filenames, reverse=True)

    monkeypatch.setattr(music_files.os, "walk", listed_backwards)
    found = [f.relative_to(tmp_path.resolve()).as_posix() for f in music_files.iter_audio_files([tmp_path])]
    assert found == ["0.wav", "a/z.mp3", "a/c/3.wav", "b/1.flac", "b/2.wav"]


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
    wait(app, lambda: not w.jobs.busy)              # (it looks at the music folders)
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


def test_analysis_versions_and_analysing_again(tmp_path, monkeypatch):
    """Every analysis records the libraries that made it; songs from another librosa are found, analysed
    again on request, and their spaces are then due."""
    from hz441 import project as project_module
    from hz441.features import batch
    from hz441.versions import WATCHED, installed, installed_before

    music = tmp_path / "music"
    music.mkdir()
    for i, f in enumerate((220, 247, 262)):
        sf.write(music / f"song {i}.wav", tone_song([f, f * 1.5], seconds_each=4.0, seed=i), SR)
    p = Project(tmp_path / "data")
    p.add_source(music)
    p.scan()
    assert p.extract(workers=1) == (3, 0)
    ids = p.analysed_ids()
    now = installed()[WATCHED]
    assert set(installed()) >= {"librosa", "numpy", "scipy"}
    assert set(p.library.analysis_versions(p.cfg.key, WATCHED).values()) == {now}
    assert p.other_versions() == {} and p.extract(again=True) == (0, 0)
    p.fit("all", ("timbre", "loudness"), n_components=3, n_states=4)
    assert "all" not in p.stale_spaces()
    # Another librosa is installed: every song differs; one analysed with it, the other two do.
    newer = {**installed(), WATCHED: "99.0"}
    for module in (project_module, batch):
        monkeypatch.setattr(module, "installed", lambda: newer)
    assert p.other_versions() == {now: 3} == p.status()["other_versions"]
    p.library.record_features(ids[0], p.cfg.key, status="ok", versions=newer)
    assert p.other_versions() == {now: 2} and "all" in p.stale_spaces()
    # A song whose file is away keeps its analysis; the other is analysed again.
    path = p.tracks()[ids[1]].path
    os.rename(path, path + ".away")
    before = p.store.path(ids[2]).stat().st_mtime_ns
    assert p.extract(workers=1, again=True) == (1, 0) and p.other_versions() == {now: 1}
    assert p.store.path(ids[2]).stat().st_mtime_ns > before and p.analysed_ids() == ids
    os.rename(path + ".away", path)
    assert p.collection().older == {ids[1]}
    assert p.extract(workers=1, again=True) == (1, 0) and p.other_versions() == {}
    # Only the songs that are asked for, whatever analysed them.
    before = [p.store.path(t).stat().st_mtime_ns for t in ids]
    p.library.record_features(ids[2], p.cfg.key, status="error", error="broken")
    assert p.library.failures(p.cfg.key) == {ids[2]: "broken"} == p.collection().failed
    assert p.extract(workers=1, again=[ids[0], ids[2]]) == (2, 0) and p.library.failures(p.cfg.key) == {}
    assert [p.store.path(t).stat().st_mtime_ns > b for t, b in zip(ids, before)] == [True, False, True]
    assert p.extract(again=[]) == (0, 0)
    assert "all" in p.spaces_to_fit()
    p.update_spaces(only=["all"])
    assert "all" not in p.stale_spaces()
    # A catalog from before versions were recorded: known where the installed library was already there.
    db = p.library.db
    with db:
        db.execute("ALTER TABLE features DROP COLUMN versions")
        db.execute("UPDATE features SET updated = 1000 WHERE track_id = ?", (ids[0],))
    p.close()
    assert installed_before(1000.0) == {}
    p = Project(tmp_path / "data")
    used = p.library.analysis_versions(p.cfg.key, WATCHED)
    assert used == {ids[0]: "", ids[1]: now, ids[2]: now} and p.other_versions() == {"": 1, now: 2}
    with p.library.db:                       # nothing known: nothing says that they differ
        p.library.db.execute("UPDATE features SET versions = NULL")
    assert p.other_versions() == {}
    p.close()


def test_models_are_plain_arrays(project, tmp_path):
    """A space's model opens without scikit-learn's objects; one pickled by an earlier version is converted,
    and one that no longer opens makes its space due."""
    import pickle

    from sklearn.decomposition import IncrementalPCA
    from sklearn.preprocessing import StandardScaler

    from hz441.embedding.model import EmbeddingModel, _model, convert_pickled_model, load_model, save_model

    saved = project.load_model("all")
    emb = project.load_embedding("all")
    assert isinstance(saved.measures, tuple) and np.allclose(saved.explained_variance_ratio, emb.explained_variance_ratio)
    assert np.allclose(np.linalg.norm(saved.components, axis=1), 1)
    # The same numbers as scikit-learn's.
    x = np.random.default_rng(0).normal(size=(200, 6)) * [1, 2, 3, 4, 5, 6] + 10
    w = np.array([1, 1, 0.5, 0.5, 2, 2.0])
    scaler = StandardScaler().fit(x)
    pca = IncrementalPCA(n_components=3).fit(scaler.transform(x) * w)
    want = pca.transform(scaler.transform(x) * w)
    model = _model(("a", "b"), np.array([0, 0, 0, 1, 1, 1]), w, scaler, pca)
    assert np.allclose(model.transform(x), want, atol=1e-5)
    assert np.allclose(model.standardised(want), pca.inverse_transform(want) / w)
    save_model(model, tmp_path / "a.model")
    assert np.array_equal(load_model(tmp_path / "a.model").transform(x), model.transform(x))
    # The old file: a pickle of a model holding the scaler and the PCA themselves.
    old = EmbeddingModel.__new__(EmbeddingModel)
    vars(old).update(measures=("a", "b"), columns=model.columns, weights=w, scaler=scaler, pca=pca)
    (tmp_path / "b.model.pkl").write_bytes(pickle.dumps(old))
    assert convert_pickled_model(tmp_path / "b.model.pkl")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.model", "b.model"]
    assert np.array_equal(load_model(tmp_path / "b.model").transform(x), model.transform(x))
    (tmp_path / "c.model.pkl").write_bytes(b"x")
    assert not convert_pickled_model(tmp_path / "c.model.pkl") and (tmp_path / "c.model.pkl").exists()
    # A sound space without its model is due.
    f = project.space_dir() / "all.model"
    f.rename(tmp_path / "kept")
    try:
        assert "all" in project.stale_spaces()
    finally:
        (tmp_path / "kept").rename(f)
    assert "all" not in project.stale_spaces()


def _old_analyses(tmp_path):
    """A project with the current analysis (empty) and two old ones: one in the catalog, one not."""
    import json

    from hz441.config import FeatureConfig

    music = tmp_path / "music"
    music.mkdir()
    sf.write(music / "song.wav", tone_song([220], seconds_each=2.0), SR)
    p = Project(tmp_path / "data")
    p.add_source(music)
    p.scan()
    tid = p.library.tracks()[0].id
    keys = []
    for cfg, songs in ((FeatureConfig(version=1), 1), (FeatureConfig(version=2, n_mels=40), 3)):
        keys.append(cfg.key)
        folder = p.data_dir / "features" / cfg.key
        (folder / "0000").mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(cfg.to_dict()))
        (folder / "profiles.npz").write_bytes(b"x" * 100)
        for i in range(songs):
            (folder / "0000" / f"{i}.npz").write_bytes(b"x" * 1000)
        spaces = p.data_dir / "embeddings" / cfg.key / "s1"
        spaces.mkdir(parents=True)
        for name in ("all.npz", "all.model.pkl", "all.json"):
            (spaces / name).write_bytes(b"x" * 2000)
    p.library.record_features(tid, keys[0], status="ok")
    p.library.record_features(tid, p.cfg.key, status="ok")
    return p, tid, keys


def test_old_analyses(tmp_path):
    from hz441.old_analyses import size_text

    p, tid, (one, two) = _old_analyses(tmp_path)
    for name in ("notes", "0123456789ab"):               # not named like a key: not ours to list or delete
        (p.data_dir / "features" / name).mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "1.npz").write_bytes(b"x")
    (p.data_dir / "features" / "aaaaaaaaaa").symlink_to(outside)
    found = {a.key: a for a in p.old_analyses()}
    assert set(found) == {one, two}
    assert (found[one].songs, found[one].catalogued, found[one].spaces) == (1, 1, ["s1/all"])
    assert (found[two].songs, found[two].catalogued) == (3, 0) and found[two].size > 3 * 1000 + 100 + 3 * 2000
    assert found[one].describe(p.cfg) == "version 1" and found[two].describe(p.cfg) == "version 2, n_mels 40"
    # Neither the one in use nor anything else can be deleted.
    for key in (p.cfg.key, "notes", "0123456789ab", "", "..", "../features"):
        with pytest.raises(ValueError):
            p.delete_old_analysis(key)
    p.delete_old_analysis(one)
    assert [a.key for a in p.old_analyses()] == [two] and p.library.analysis_keys() == [p.cfg.key]
    assert not (p.data_dir / "features" / one).exists() and not (p.data_dir / "embeddings" / one).exists()
    assert p.store.root.exists() and p.analysed_ids() == [tid] and (outside / "1.npz").exists()
    # Only its record in the catalog left: still listed, and goes too.
    p.library.record_features(tid, one, status="ok")
    assert {a.key for a in p.old_analyses()} == {one, two}
    p.delete_old_analysis(one)
    p.delete_old_analysis(two)
    assert p.old_analyses() == [] and (p.data_dir / "features" / "notes").exists()
    assert [size_text(n) for n in (0, 999, 93_400_000, 2_410_000_000)] == ["0 bytes", "999 bytes", "93 MB", "2.4 GB"]
    p.close()


def test_old_analyses_dialog(tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QMessageBox

    from hz441.gui.dialogs import OldAnalysesDialog

    QApplication.instance() or QApplication([])
    p, _, (one, two) = _old_analyses(tmp_path)
    d = OldAnalysesDialog(p.old_analyses(), p.cfg)
    assert d.ticked() == [] and not d.delete_button.isEnabled()
    row = next(i for i, a in enumerate(d.found) if a.key == two)
    assert d.table.item(row, 0).text() == "Version 2, n_mels 40" and "not in the catalog" in d.table.item(row, 1).text()
    d.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
    assert d.delete_button.isEnabled() and [a.key for a in d.ticked()] == [two]
    asked = []

    def answer(button):
        return lambda *args: asked.append(args) or button

    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.No))
    d.delete_button.click()
    assert d.chosen == [] and "cannot be undone" in asked[0][2] and asked[0][-1] == QMessageBox.StandardButton.No
    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.Yes))
    d.delete_button.click()
    assert [a.key for a in d.chosen] == [two] and len(p.old_analyses()) == 2      # the caller deletes
    p.close()

"""The library: sources, scans, tags, selections, playlists, the data folder."""

import os
from pathlib import Path

import pytest
import soundfile as sf

from hz441 import Project
from hz441.embedding import STANDARD_SPACES

from helpers import SR, tone_song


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

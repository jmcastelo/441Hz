"""The Song panel: recurrence and forms."""

import os

import numpy as np
import pytest


def _settle(app, done, seconds=20.0):
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not done():
        app.processEvents()
        time.sleep(0.01)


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
    from hz441.gui.part_colours import GROUND
    from hz441.gui.song_squares import HELD, PLAIN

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
    assert song.recurrence is not None and song.square.similarity.image.isVisible() and not song.square.recurrence.image.isVisible()
    assert "repeats" in song.rec_info.text() and "stays" in song.rec_info.text()
    song.matrix.setCurrentIndex(song.matrix.findData("recurrence"))
    assert QSettings().value("song/matrix") == "recurrence"
    assert song.square.recurrence.image.isVisible() and not song.square.similarity.bar.isVisible()
    assert "Recurrence" in song.square.getPlotItem().titleLabel.text
    _settle(app, lambda: song.returns is not None)              # read with the chord options
    img = song.square.recurrence.image.image
    hit = (img != GROUND.getRgb()[:3]).any(axis=-1)
    assert img.dtype == np.uint8 and hit.any() and not hit.all()
    colours = {tuple(c) for c in np.round(255 * np.vstack([FORM_RGBA[:, :3], PLAIN, HELD])).astype(int).tolist()}
    assert {tuple(c) for c in img[hit].tolist()} <= colours          # a part's colour (or white), or held grey
    seeks = []
    w.state.seekRequested.connect(lambda t, sec: seeks.append((t, sec)))
    if song.recurrence.longest is not None or song.returns.found.bands:
        assert "<a href=" in song.rec_info.text()
        song.rec_info.linkActivated.emit("12.5")
        assert seeks == [(tid, 12.5)]
    song.matrix.setCurrentIndex(song.matrix.findData("similarity"))
    assert song.square.similarity.image.isVisible() and song.square.similarity.bar.isVisible()
    assert not song.square.recurrence.image.isVisible()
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


def test_returns_under_the_chord_options(project, monkeypatch):
    """The Song panel's recurrence plot read with the chord options shared with the portrait: the returns
    outlined (the portrait's chords), the longest dashed and in the line, held sounds in grey; hover
    names a return; Show: Off outlines none; a change in either panel's form changes both and the plot,
    not the fixed measures; a context space's plot reads its own returns and says where the portrait's
    come from."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import sys
    import traceback

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.analysis import chords as C
    from hz441.analysis import recurrence as R
    from hz441.gui.app import MainWindow
    from hz441.gui.song_squares import HELD

    real = C.song_distances

    def distances(space, tid):                  # a held sound, then a 16-beat loop: blocks and diagonals
        rng = np.random.default_rng(3)          # (all its pairs fit within the 5 % threshold)
        sl = space.rows(tid)
        n = sl.stop - sl.start
        x = np.tile(rng.standard_normal((16, 4)), (n // 16 + 1, 1))[:n] + 0.01 * rng.standard_normal((n, 4))
        x[:10] = x[0] + 0.001 * rng.standard_normal((10, 4))
        return C.SongDistances(rows=np.arange(sl.start, sl.stop), start=sl.start, beats=n, d=R.distances(x))

    monkeypatch.setattr(C, "song_distances", distances)
    monkeypatch.setattr(R, "MIN_BEATS", 16)
    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    w = MainWindow(project)
    try:
        w.resize(1600, 1000)
        w.show()
        w.docking.builtin["Everything"].trigger()
        for _ in range(10):
            app.processEvents()
        w.state.load_embedding("all")
        emb = w.state.embedding
        tid = int(emb.track_ids[0])
        w.state.set_focus(tid)
        song = w.docking.docks["song"].widget()
        song._choose_track(force=True)
        song.matrix.setCurrentIndex(song.matrix.findData("recurrence"))
        assert not song.chords_button.isHidden()
        _settle(app, lambda: song.returns is not None and song.returns.r is not None)
        bands = song.returns.found.bands
        assert bands and song.finder.key(tid, source=False) == song.finder.key(tid)    # one answer for both panels
        xs, _ys = song.square.recurrence.outlines.getData()
        assert (0 if xs is None else len(xs)) == 6 * (len(bands) - 1)   # every return but the longest, both sides
        assert len(song.square.recurrence.longest.getData()[0]) == 6
        assert "(chord options)" in song.rec_info.text() and "(fixed)" in song.rec_info.text()
        assert f"longest return: {bands[0].beats} beats" in song.rec_info.text()
        img = song.square.recurrence.image.image
        assert (img == np.round(255 * HELD)).all(axis=-1).any()               # the held sound, grey
        # Hover a return: named; off it: nothing.
        t = emb.times[emb.rows(tid)]
        b = bands[-1]
        assert song.square.recurrence.band_at(float(t[b.a0]) + 0.01, float(t[b.b0]) + 0.01) is not None
        assert song.square.recurrence.band_at(float(t[b.b0]) + 0.01, float(t[b.a0]) + 0.01) is not None    # the mirror
        # The portrait's form follows the Song panel's; the fixed measures do not move.
        fixed = song.rec_info.text().split(" (fixed)")[0]
        song.chord_form.rate.setValue(10)
        _settle(app, lambda: w.state.chords.options.rate == 0.10 and song.returns is not None
                and song.returns.detection.rate == 0.10)
        assert w.portraits.image.chord_form.options().rate == 0.10
        assert song.rec_info.text().split(" (fixed)")[0] == fixed
        assert song.returns.r.sum() > 0
        # Show: Off (from the portrait's form): no outlines, the fixed longest return.
        w.portraits.image.chord_form.show_box.setCurrentIndex(w.portraits.image.chord_form.show_box.findData("off"))
        _settle(app, lambda: w.state.chords.options.show == "off")
        app.processEvents()
        assert song.chord_form.options().show == "off" and not song._bands()
        assert len(song.square.recurrence.outlines.getData()[0] or []) == 0 and "(chord options)" not in song.rec_info.text()
        w.portraits.image.chord_form.reset()
        _settle(app, lambda: w.state.chords.options == C.ChordOptions())
        # A context space: its own plot and returns; the portrait's measured in the source.
        monkeypatch.setattr(C, "song_distances", real)
        project.fit_context_space("song ctx", "all", n_components=4, n_states=8)
        w.state.invalidate()
        w.state.load_embedding("song ctx")
        song._choose_track(force=True)
        _settle(app, lambda: song.returns is not None)
        assert song.finder.space(tid, source=False)[1] == "" and song.finder.space(tid)[1] == "all"
        assert "the portrait's chords are measured in 'all'" in song.rec_info.text()
        assert not errors, "".join(traceback.format_exception(*errors[0]))
    finally:
        w.close()
        if "song ctx" in project.embeddings():
            project.delete_space("song ctx")
        QSettings().clear()

"""The Portraits panel: the focused song's portrait, its clicks, playhead and export; the herbarium's
order, clicks and marks; the layouts that place the panel beside the 3D view."""

import dataclasses
import os

import numpy as np
from helpers import pick


def _window(project, monkeypatch, settings=None):
    import sys

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    for k, v in (settings or {}).items():
        QSettings().setValue(k, v)
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    w = MainWindow(project)
    w.resize(1600, 1000)
    w.show()
    for _ in range(10):
        app.processEvents()
    return app, w, errors


def _settle(app, done, seconds=20.0):
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not done():
        app.processEvents()
        time.sleep(0.01)


def test_portrait(project, monkeypatch, tmp_path):
    """The focused song's portrait: drawn, with its chords worked out in the background; a click plays
    a beat, a double-click plays on; the playhead only while the song plays; Hairy and Smooth; the
    legend; PNG and SVG export."""
    import traceback

    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtTest import QTest

    from hz441.analysis.portrait import OUTER, RADIUS_IN
    from hz441.gui.portrait_view import RIM, RIM_WIDTH

    assert RIM - RIM_WIDTH / 2 > OUTER       # the ribbon stays inside the rim's arcs

    app, w, errors = _window(project, monkeypatch)
    panel = w.portraits
    w.docking.builtin["Everything"].trigger()
    for _ in range(10):
        app.processEvents()
    pick(panel.choice.view, "portrait")
    view = panel.views["sound"]
    emb = w.state.embedding
    tid = int(emb.track_ids[1])
    w.state.set_focus(tid)
    app.processEvents()
    assert view.portrait is not None and view.portrait.track_id == tid and view.isVisible()
    _settle(app, lambda: view.chords is not None)
    assert view.chords is not None                   # the test songs are too short: no chords, but answered
    # A click on a beat plays it; a double-click plays on from it.
    asked, seeks = [], []
    w.state.excerptsRequested.connect(lambda ex, _k: asked.append(ex))
    w.state.seekRequested.connect(lambda t, s: seeks.append((t, s)))
    pt = view.portrait
    b = len(pt.start) // 3
    cx, cy, radius = view._frame(view.width(), view.height())
    theta = (pt.start[b] + pt.end[b]) / 2
    r = (pt.radius[b] if pt.audible[b] else RADIUS_IN) * radius
    pos = QPointF(cx + r * np.sin(theta), cy - r * np.cos(theta)).toPoint()
    assert view.beat_under(pos.x(), pos.y()) == b
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pos)
    assert asked and asked[-1][0][0] == tid and np.isclose(asked[-1][0][1], pt.times[b])
    QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=pos)
    assert seeks and seeks[-1] == (tid, float(pt.times[b]))
    # On the rings, a click plays the whole part, or the phrase, and it alone; a double-click plays on from its start.
    from hz441.gui import portrait_view as PV
    w.portraits.resize(700, 700)
    view.resize(640, 640)
    cx, cy, radius = view._frame(view.width(), view.height())
    assert radius >= PV.PHRASES_FROM
    times = np.r_[pt.times, pt.times[0] + pt.duration]
    for ring, pieces in ((RIM, pt.parts), (PV.PHRASES, pt.phrases)):
        a, e, _ = pieces[-1]
        pos = PV._point(cx, cy, ring * radius, (pt.start[a] + pt.end[e - 1]) / 2).toPoint()
        assert view.piece_under(pos.x(), pos.y()) == (a, e, ring != RIM)
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pos)
        assert asked[-1][0][0] == tid and np.allclose(asked[-1][0][1:], (times[a], times[e]))
        QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=pos)
        assert seeks[-1] == (tid, float(times[a]))
        assert "Click to play it" in PV.describe_piece(pt, a, e, ring != RIM)
        dark = view.grab().toImage()
        view._set_piece((a, e, ring != RIM))
        assert view.grab().toImage().pixelColor(pos).lightness() > dark.pixelColor(pos).lightness()      # lit
        view._set_piece(None)
    assert view.piece_under(cx + 0.5 * radius, cy) is None
    # The playhead: only while this song plays.
    w.state.set_current_track(int(emb.track_ids[0]), 1.0)
    assert view.playhead is None
    w.state.set_current_track(tid, 2.0)
    w.state.set_position(3.0)
    assert view.playhead == 3.0
    # Drawn over the picture: the playing beat lit, an arrowhead in the gap at the rim, no line.
    b = view.playing_beat()
    assert b is not None and pt.start[b] <= pt.angle(3.0) < pt.end[b] + 1e-9
    lit = view.grab().toImage()
    view.set_playhead(None)
    plain = view.grab().toImage()
    view.set_playhead(3.0)
    theta = pt.angle(3.0)
    tip = QPointF(cx + (PV.OUTER + 0.02) * radius * np.sin(theta), cy - (PV.OUTER + 0.02) * radius * np.cos(theta))
    assert lit.pixel(tip.toPoint()) != plain.pixel(tip.toPoint())          # the arrowhead
    centre = QPointF(cx + 0.06 * radius * np.sin(theta), cy - 0.06 * radius * np.cos(theta))
    assert lit.pixel(centre.toPoint()) == plain.pixel(centre.toPoint())    # no line through the centre
    # Saved images show the portrait alone, whether or not the song plays.
    with_head, without = tmp_path / "with.png", tmp_path / "without.png"
    view.save(str(with_head), size=400)
    view.set_playhead(None)
    view.save(str(without), size=400)
    view.set_playhead(3.0)
    assert QImage(str(with_head)) == QImage(str(without))
    # The phrases: a ring inside the parts', in large portraits only; named on hovering.
    a, b, part, k, of = PV.phrase_places(pt)[-1]
    assert k == of - 1 and f"Phrase {of} of {of} in it: {b - a} beats" in PV.describe_beat(
        dataclasses.replace(pt, audible=np.ones(len(pt.start), bool)), a)
    assert OUTER < PV.PHRASES - PV.PHRASES_WIDTH / 2 and PV.PHRASES + PV.PHRASES_WIDTH / 2 < RIM - RIM_WIDTH / 2
    for size, there in ((400, True), (100, False)):
        img = QImage(size, size, QImage.Format.Format_RGB32)
        img.fill(PV.BACKGROUND)
        painter = QPainter(img)
        PV.paint_portrait(painter, pt, size / 2, size / 2, size / 2)
        painter.end()
        q = PV._point(size / 2, size / 2, PV.PHRASES * size / 2, (pt.start[a] + pt.end[b - 1]) / 2)
        assert (img.pixelColor(int(q.x()), int(q.y())) != PV.BACKGROUND) == there

    # Hairy and Smooth: two portraits of the song.
    hairy = view.portrait
    pick(panel.options.portrait.ribbon, "smooth")
    assert view.portrait is not hairy and np.abs(np.diff(view.portrait.radius)).mean() <= np.abs(np.diff(hairy.radius)).mean()
    # Export: a picture that is not blank, with and without the legend; an SVG drawing.
    png, svg = tmp_path / "p.png", tmp_path / "p.svg"
    view.save(str(png), size=600)
    img = QImage(str(png))
    assert img.height() == img.width() == 600                         # the legend over the portrait
    framed = view._frame(view.width(), view.height())
    panel.image.legend.setChecked(False)
    assert view._frame(view.width(), view.height()) == framed         # the portrait keeps its size
    panel.image.legend.setChecked(True)
    assert len({img.pixel(x, y) for x in range(0, 600, 7) for y in range(0, 600, 7)}) > 20
    panel.image.legend.setChecked(False)
    assert not view.legend
    view.save(str(svg), size=600)
    assert svg.read_text().lstrip().startswith("<?xml") and "<path" in svg.read_text()
    # No song: a message, nothing to click.
    w.state.set_focus(-1)
    w.state.set_shown([])
    app.processEvents()
    assert view.portrait is None and view.beat_under(cx, cy - 0.5 * radius) is None
    assert not errors, "".join(traceback.format_exception(*errors[0]))
    w.close()


def test_chord_options(project, monkeypatch):
    """The Chords form: each change of a detection option finds the chords again from the song's kept
    distances (once computed), a change of colour only redraws, Show: Off draws none, Each repeat to
    the next keeps one lag; Reset; every option remembered (the application's, under `chords/…`)."""
    import traceback

    from PySide6.QtCore import QSettings

    from hz441.analysis import chords as C
    from hz441.analysis import recurrence as R
    from hz441.gui.app import MainWindow

    rng = np.random.default_rng(1)
    computed, searched = [], []
    real_find = C.find

    def distances(space, tid):                    # an 8-beat loop with one beat changed in each copy
        n = space.rows(tid).stop - space.rows(tid).start
        x = np.tile(rng.standard_normal((8, 4)), (n // 8 + 1, 1))[:n] + 0.01 * rng.standard_normal((n, 4))
        x[5::8] += rng.standard_normal((len(x[5::8]), 4)) * (np.arange(len(x[5::8])) % 2)[:, None]
        computed.append(tid)
        return C.SongDistances(rows=np.arange(n), start=0, beats=n, d=R.distances(x))

    def find(sd, options, period=None):
        searched.append(options)
        return real_find(sd, options, period)

    monkeypatch.setattr(C, "song_distances", distances)
    monkeypatch.setattr(C, "find", find)
    app, w, errors = _window(project, monkeypatch, {"chords/show": "off"})    # remembered: Off
    try:
        panel, view, form = w.portraits, w.portraits.views["sound"], w.portraits.image.chord_form
        assert form.options().show == "off" and w.state.chords.options.show == "off"
        w.docking.builtin["Everything"].trigger()
        pick(panel.choice.view, "portrait")
        w.state.set_focus(int(w.state.embedding.track_ids[0]))
        _settle(app, lambda: view.portrait is not None and view.chords is not None)
        assert view.chord_options.show == "off" and not view.chords.bands
        panel.image.chords.click()                     # the form opens under the button
        assert form.isVisible() and form.y() >= panel.image.chords.mapToGlobal(panel.image.chords.rect().topLeft()).y()
        form.hide()
        form.reset()
        _settle(app, lambda: view.chord_options.show == "all" and view.chords.bands)
        assert view.chord_options == C.ChordOptions() and len(computed) == 1
        every = view.chords
        assert every.repeats > 0 and 0 < every.coverage <= 1
        # Without bridging, the changed beats break the loop: fewer beats joined; found from the kept distances.
        form.gap.setValue(0)
        _settle(app, lambda: view.chord_options.gap == 0 and view.chords is not every)
        assert view.chords.coverage < every.coverage and len(computed) == 1
        # Each repeat to the next, 8 beats apart: one lag only; lags 1–3 skipped.
        form.gap.setValue(1)
        pick(form.show_box, "next")
        assert form.lag.isEnabled() and form.tolerance.isEnabled()
        form.lag.setValue(1)
        assert form.lag.value() == 4
        form.lag.setValue(8)
        form.tolerance.setValue(0)
        _settle(app, lambda: view.chord_options.lag == 8 and view.chords.lag == 8)
        assert view.chords.bands and all(b.b0 - b.a0 == 8 for b in view.chords.bands)
        # Colour only: redrawn, not found again.
        n = len(searched)
        form.lighten.setValue(10)
        _settle(app, lambda: view.chord_options.lighten == 0.10)
        app.processEvents()
        assert len(searched) == n
        chosen = form.options()
        assert QSettings().value("chords/lighten") in (10, "10")
        # Remembered: a new window has the same options.
        w2 = MainWindow(project)
        assert w2.portraits.image.chord_form.options() == chosen
        w2.close()
        # Reset: the defaults, saved.
        form.reset()
        assert form.options() == C.ChordOptions() and not form.lag.isEnabled()
        _settle(app, lambda: w.state.chords.options == C.ChordOptions())
        assert QSettings().value("chords/show") == "all"
        assert not errors, "".join(traceback.format_exception(*errors[0]))
    finally:
        w.close()


def test_herbarium(project, monkeypatch):
    """The herbarium: every song of the space drawn, in the chosen order; a click focuses a song, a
    double-click plays it; the focused and playing songs marked; the checked songs, an artist or an
    album instead of all."""
    import traceback

    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    app, w, errors = _window(project, monkeypatch)
    panel = w.portraits
    w.docking.builtin["Everything"].trigger()
    for _ in range(10):
        app.processEvents()
    pick(panel.choice.view, "herbarium")
    grid = panel.herbarium.grid
    emb = w.state.embedding
    _settle(app, grid.done)
    assert grid.done() and len(grid.songs) == len(emb.track_ids)
    assert all(grid.cache[int(t)] is not None for t in emb.track_ids)
    assert not panel.image.legend.isVisible() and panel.songs.order.isVisible()
    # Ordered by duration: shortest first.
    pick(panel.songs.order, "duration")
    durations = [float(emb.durations[emb.rows(t)].sum()) for t, _ in grid.songs]
    assert durations == sorted(durations)
    pick(panel.songs.order, "loudness")
    assert [t for t, _ in grid.songs] == panel.order.songs(None, "loudness")
    pick(panel.songs.order, "songstat.duration")
    _settle(app, lambda: grid.songs and panel.order.values([t for t, _ in grid.songs], "songstat.duration") is not None)
    # Clicks: the second song focused, then played.
    seeks = []
    w.state.seekRequested.connect(lambda t, s: seeks.append((t, s)))
    cw, ch = grid.cell()
    at = QPoint(cw + cw // 2, ch // 2) if grid.cols > 1 else QPoint(cw // 2, ch + ch // 2)
    second = grid.songs[1][0]
    assert grid.song_at(at.x(), at.y()) == second
    QTest.mouseClick(grid, Qt.MouseButton.LeftButton, pos=at)
    assert w.state.focus == second and grid.focus == second
    QTest.mouseDClick(grid, Qt.MouseButton.LeftButton, pos=at)
    assert seeks[-1] == (second, 0.0)
    w.state.set_current_track(grid.songs[0][0], 0.0)
    assert grid.playing == grid.songs[0][0]
    # The songs: the checked ones, an artist, an album; then all again.
    pool = panel.songs.songs
    w.state.set_shown([int(t) for t in emb.track_ids[:2]])
    pick(pool, "checked")
    assert sorted(t for t, _ in grid.songs) == sorted(int(t) for t in emb.track_ids[:2])
    w.state.set_shown([int(emb.track_ids[2])])                  # checked songs followed as they change
    assert [t for t, _ in grid.songs] == [int(emb.track_ids[2])]
    # The test songs have no tags: give them two artists, one with two albums.
    import dataclasses

    real = w.state.project.tracks()
    ids = [int(t) for t in emb.track_ids]
    tags = {t: ("Ann", "First") if k < 2 else ("Ann", "Second") if k < 3 else ("Bob", "Third")
            for k, t in enumerate(ids)}
    tagged = {t: dataclasses.replace(tr, artist=tags[t][0], album=tags[t][1]) if t in tags else tr
              for t, tr in real.items()}
    monkeypatch.setattr(w.state.project, "tracks", lambda: tagged)
    panel.songs.chooser.refill()
    for key, want in (("artist:Ann", ids[:3]), ("album:Ann\x1fFirst", ids[:2]), ("album:Bob\x1fThird", ids[3:])):
        pick(pool, key)
        assert pool.currentData() == key and sorted(t for t, _ in grid.songs) == sorted(want), key
    pick(pool, "all")
    assert len(grid.songs) == len(emb.track_ids)
    # A larger size: drawn again at that size.
    panel.songs.size.setValue(160)
    _settle(app, grid.done)
    pix = grid.cache[second]
    assert grid.size_px == 160 and round(pix.width() / pix.devicePixelRatio()) == 160
    assert not errors, "".join(traceback.format_exception(*errors[0]))
    w.close()


def test_only_what_is_shown_is_drawn(project, monkeypatch):
    """One picture at a time is kept up to date; the herbarium is drawn again when its pictures, its songs or the space changed,
    not on every visit."""
    app, w, errors = _window(project, monkeypatch)
    panel, options = w.portraits, w.portraits.options

    def drawn():
        return [name for name, picture in panel.pictures.items() if picture.shown]

    for view, names in (("portrait", ["sound"]), ("wheel", ["wheel"]), ("tapestry", ["tapestry"]), ("keypath", ["keypath"])):
        pick(panel.choice.view, view)
        assert drawn() == names
    grid, filled = panel.herbarium.grid, []
    monkeypatch.setattr(panel.herbarium, "set_songs", lambda songs, *a: (filled.append(len(songs)), grid.set_songs(songs, *a)))
    pick(panel.choice.view, "herbarium")
    assert drawn() == [] and len(filled) == 1

    def visit(change):
        """Whether the herbarium is drawn again after a change made while a large picture is shown."""
        pick(panel.choice.view, "wheel")
        before = len(filled)
        change()
        assert len(filled) == before                                  # not while it is hidden
        pick(panel.choice.view, "herbarium")
        return len(filled) > before

    assert not visit(lambda: None)
    assert not visit(lambda: pick(options.wheel.colour, "parts"))     # it draws portraits, not wheels
    assert not visit(lambda: pick(options.fold.group_box, 5))
    assert visit(lambda: pick(options.portrait.ribbon, "smooth"))
    assert visit(lambda: panel.songs.size.setValue(100))
    assert visit(lambda: w.state.set_shown([])) == (panel.songs.songs.currentData() == "checked")
    pick(panel.choice.drawn, "grooves")
    assert visit(lambda: pick(options.fold.group_box, 3)) and not errors, errors
    w.close()


def test_chords_in_a_context_space(project, monkeypatch):
    """A context space's portrait takes its chords from the source space (where the beats are placed
    by their own sound), and the legend says so."""
    import time
    import traceback

    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage, QPainter

    from hz441.analysis import chords as C
    from hz441.analysis import portrait as P
    from hz441.gui import portrait_view as PV

    project.fit_context_space("portrait ctx", "all", n_components=4, n_states=8)
    measured = []

    def distances(space, tid):                        # the test songs are too short for real repeats
        measured.append(space.name)
        return C.SongDistances(rows=np.arange(80), start=0, beats=80, d=np.ones((80, 80), np.float32))

    def find(sd, options, period=None):
        if options.show == "off":
            time.sleep(0.3)                          # a slow search: hiding the chords does not wait for it
        return C.Found([P.ChordBand(0, 8, 10, 18)], 1, 16 / 80, None)

    monkeypatch.setattr(C, "song_distances", distances)
    monkeypatch.setattr(C, "find", find)
    app, w, errors = _window(project, monkeypatch)
    try:
        panel, view = w.portraits, w.portraits.views["sound"]
        w.docking.builtin["Everything"].trigger()
        pick(panel.choice.view, "portrait")
        for name, source in (("portrait ctx", "all"), ("all", "")):
            w.state.load_embedding(name)
            w.state.set_focus(int(w.state.embedding.track_ids[0]))
            _settle(app, lambda: view.portrait is not None and view.chords is not None)
            assert view.chords and view.chords_from == source, name
            assert measured[-1] == "all", name
        # Drawn as a band: its ends a gap inside their wedges, its curves inside the ribbon's disk.
        assert view.bands == [P.ChordBand(0, 8, 10, 18)]
        pt, band = view.portrait, view.bands[0]
        rd = PV.chord_disk(pt)
        inner = (pt.radius - pt.half)[pt.audible]
        assert abs(rd - max(float(inner.min()) - PV.CHORD_GAP, 0.05)) < 1e-9
        path = PV.chord_path(pt, band, 0.0, 0.0, 100.0, rd)
        beats = list(range(band.a0, band.a1)) + list(range(band.b0, band.b1))
        for i in range(201):
            q = path.pointAtPercent(i / 200)
            r, th = float(np.hypot(q.x(), q.y())), float(np.arctan2(q.x(), -q.y()) % (2 * np.pi))
            if r <= rd * 100 + 0.5:
                continue                                       # in the disk: no wedge there
            mine = [b for b in beats if pt.start[b] + 1e-4 < th < pt.end[b] - 1e-4]
            edge = any(min(abs(th - pt.start[b]), abs(th - pt.end[b])) <= 1e-4 for b in beats)
            assert mine or edge, (r, th)                       # outside it, only under its own beats …
            assert all(r <= (pt.radius[b] - pt.half[b] - PV.CHORD_GAP) * 100 + 0.5
                       for b in mine if pt.audible[b])          # … and inside their wedges by the gap
                                                               # (steps between beats lie on their edge)
        # Colours: lightened towards LIGHT, as opaque as chosen; dark passages most.
        plain_c = PV.passage_colour(pt, 0, 8, 0.5)
        light_c = PV.passage_colour(pt, 0, 8, 0.5, lighten=0.6)
        assert abs(plain_c.alphaF() - 0.5) < 1e-3 and abs(light_c.alphaF() - 0.5) < 1e-3
        if plain_c.lightnessF() < PV.LIGHT:
            want = plain_c.lightnessF() + (PV.LIGHT - plain_c.lightnessF()) * 0.6
            assert abs(light_c.lightnessF() - want) < 0.01
        # The legend's row: what is drawn and how; the options that differ named; none found said so.
        opts = C.ChordOptions(show="next", lag=16, gap=0, shortest=12)
        assert PV.chords_caption(C.Found([band], 3, 0.2, 16), opts) == (
            "Chords, each repeat to the next (16 beats apart ± 1): 1 band, 20 % of the beats "
            "(stays dropped, no gaps bridged, 5 %, from 12 beats)")
        assert PV.chords_caption(C.Found([], 0, 0.0, None), C.ChordOptions(held="keep", rate=0.1)) == (
            "Chords: none found (held sounds kept, gaps of 1 beat, 10 %)")
        assert PV.chords_caption(None, C.ChordOptions()).startswith("Chords: being found")
        # Playing inside a chord: the beat it returns as (or came from), and a thread through the band.
        assert PV.chord_echoes(view.bands, 3) == [(band, 13)]
        assert PV.chord_echoes(view.bands, 13) == [(band, 3)] and PV.chord_echoes(view.bands, 9) == []
        thread = PV.thread_path(pt, 3, 13, 0.0, 0.0, 100.0, rd)
        for q, x in ((thread.pointAtPercent(0), 3), (thread.pointAtPercent(1), 13)):
            th = float(np.arctan2(q.x(), -q.y()) % (2 * np.pi))
            assert abs(th - (pt.start[x] + pt.end[x]) / 2) < 1e-6
        view.set_playhead(None)
        plain = view.grab().toImage()
        view.set_playhead(float(pt.times[3]) + 1e-3)
        lit = view.grab().toImage()
        cx, cy, radius = view._frame(view.width(), view.height())
        th = (pt.start[13] + pt.end[13]) / 2
        q = QPointF(cx + pt.radius[13] * radius * np.sin(th), cy - pt.radius[13] * radius * np.cos(th)).toPoint()
        assert not pt.audible[13] or lit.pixel(q) != plain.pixel(q)        # the echo's wedge lit
        view.set_playhead(None)
        # The Chords button: only with the portrait; Show: Off, the picture loses its bands.
        assert panel.image.chords.isVisible() and panel.image.chords.text().startswith("Chords: All repeats")
        view.setFixedSize(500, 400)          # a change of size would draw it anew by itself
        on = view.grab().toImage()
        pick(panel.image.chord_form.show_box, "off")
        _settle(app, lambda: view.chord_options.show == "off")
        assert view.grab().toImage() != on and panel.image.chords.text().startswith("Chords: Off")
        pick(panel.choice.view, "wheel")
        assert not panel.image.chords.isVisible()
        pick(panel.choice.view, "portrait")
        panel.image.chord_form.reset()
        _settle(app, lambda: view.chord_options.show == "all" and view.chords is not None)
        # The legend names the source space.
        rows = []
        monkeypatch.setattr(QPainter, "drawText", lambda self, *a: rows.append(str(a[-1])))
        img = QImage(400, 400, QImage.Format.Format_RGB32)
        p = QPainter(img)
        PV.paint_legend(p, panel.data.scales(), 0, 0, PV.chords_caption(view.chords, view.chord_options, "all"))
        p.end()
        assert any(r.startswith("Chords: 1 band, 20 % of the beats (stays dropped, gaps of 1 beat, 5 %, in 'all')")
                   for r in rows)
        assert not errors, "".join(traceback.format_exception(*errors[0]))
    finally:
        w.close()
        project.delete_space("portrait ctx")


def test_rhythm_wheel(project, monkeypatch, tmp_path):
    """The rhythm wheel: the focused song's wheel, its controls shown with it; a click plays a beat; the
    playhead; Group, Turn and Colour; the legend and export; the herbarium of grooves, ordered by rhythm;
    and a context space."""
    import traceback

    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest

    from hz441.gui.rhythm_view import STEPS, paint_signature, sector

    app, w, errors = _window(project, monkeypatch)
    try:
        panel, view = w.portraits, w.portraits.views["wheel"]
        w.docking.builtin["Everything"].trigger()
        for _ in range(10):
            app.processEvents()
        pick(panel.choice.view, "wheel")
        assert view.isVisible() and panel.options.fold.group_box.isVisible() and panel.options.wheel.colour.isVisible()
        assert not panel.options.portrait.ribbon.isVisible() and not panel.songs.order.isVisible() and panel.image.legend.isVisible()
        emb = w.state.embedding
        tid = int(emb.track_ids[1])
        w.state.set_focus(tid)
        app.processEvents()
        wh = view.wheel
        assert wh is not None and wh.track_id == tid and wh.auto_group
        # A click on a beat plays it, a double-click plays on.
        asked, seeks = [], []
        w.state.excerptsRequested.connect(lambda ex, _k: asked.append(ex))
        w.state.seekRequested.connect(lambda t, s: seeks.append((t, s)))
        b = int(np.flatnonzero(wh.audible)[len(wh.times) // 2])
        cx, cy, radius = view._frame(view.width(), view.height())
        a0, a1 = wh.angles(b, 3)
        r0, r1 = wh.radii(int(wh.ring[b]))
        a, r = (a0 + a1) / 2, (r0 + r1) / 2 * radius
        pos = QPointF(cx + r * np.sin(a), cy - r * np.cos(a)).toPoint()
        assert view.beat_under(pos.x(), pos.y()) == b
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pos)
        assert asked and np.isclose(asked[-1][0][1], wh.times[b])
        QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=pos)
        assert seeks and seeks[-1] == (tid, float(wh.times[b]))
        assert "beat" in view.describe(b)
        # The playhead, while this song plays.
        w.state.set_current_track(tid, 2.0)
        w.state.set_position(float(wh.times[b]))
        assert view.playhead == float(wh.times[b])
        view.repaint()
        corners = wh.edges(b)                           # of the beat's cells
        assert len(corners) == STEPS + 1 and np.isclose(corners[-1] - corners[0], 2 * np.pi / wh.group)
        # The outline moves to a beat as the hand crosses its first edge, half a step before it sounds.
        d, step = float(wh.durations[b]), 0.5 / STEPS
        edge = float(wh.times[b]) + (1 - step) * d
        assert wh.beat_under_hand(edge - 1e-3) == b and wh.beat_under_hand(edge + 1e-3) == b + 1
        assert np.isclose(np.cos(wh.hand(edge) - wh.edges(b + 1)[0]), 1)
        assert wh.beat_under_hand(float(wh.times[b])) == b and wh.beat_under_hand(1e9) == len(wh.times) - 1
        outline = sector(0, 0, 1, 2, corners)          # through every step's corner, out and back
        assert outline.elementCount() == 2 * len(corners) + 1
        for k, a in enumerate(corners):
            pt = outline.elementAt(1 + k)
            assert np.isclose(pt.x, 2 * np.sin(a)) and np.isclose(pt.y, -2 * np.cos(a))
        # Group and Turn: another wheel; Colour: another picture of the same wheel.
        pick(panel.options.fold.group_box, 3)
        assert view.wheel.group == 3 and not view.wheel.auto_group
        phase = view.wheel.phase
        panel.options.fold.turn_box.setValue(1)
        assert view.wheel.turn == 1 and view.wheel.phase == (phase + 1) % 3
        assert panel.options.fold.turn_box.maximum() == 2            # once round the group
        pick(panel.options.fold.group_box, 7)
        panel.options.fold.turn_box.setValue(5)
        assert view.wheel.group == 7 and view.wheel.turn == 5 and panel.options.fold.turn_box.maximum() == 6
        view.repaint()
        pick(panel.options.fold.group_box, 3)
        assert view.wheel.turn == panel.options.fold.turn_box.value() == 2       # five beats on in threes
        panel.options.fold.turn_box.setValue(1)
        png, svg, parts = tmp_path / "w.png", tmp_path / "w.svg", tmp_path / "parts.png"
        view.save(str(png), size=500)
        pick(panel.options.wheel.colour, "parts")
        assert view.colour == "parts"
        view.save(str(parts), size=500)
        a_img, b_img = QImage(str(png)), QImage(str(parts))
        assert a_img.width() == 500 and len({a_img.pixel(x, y) for x in range(0, 500, 7) for y in range(0, 500, 7)}) > 20
        assert a_img != b_img
        view.save(str(svg), size=500)
        assert "<path" in svg.read_text()
        # The herbarium of grooves, ordered by steadiness.
        pick(panel.choice.view, "herbarium")
        pick(panel.choice.drawn, "grooves")
        assert panel.options.fold.group_box.isVisible() and not panel.options.portrait.ribbon.isVisible() and not panel.options.wheel.colour.isVisible()
        grid = panel.herbarium.grid
        _settle(app, grid.done)
        assert grid.done() and grid.paint is paint_signature and len(grid.songs) == len(emb.track_ids)
        pick(panel.songs.order, "rhythm.steadiness")
        values = [panel.data.wheel(t).steadiness for t, _ in grid.songs]
        finite = [v for v in values if np.isfinite(v)]
        assert finite == sorted(finite) and values[:len(finite)] == finite
        pick(panel.choice.drawn, "portraits")
        assert grid.paint is not paint_signature and panel.options.portrait.ribbon.isVisible()
        # A context space draws wheels too (the percussive measures are not projected).
        project.fit_context_space("wheel ctx", "all", n_components=4, n_states=8)
        w.state.invalidate()
        w.state.load_embedding("wheel ctx")
        pick(panel.choice.view, "wheel")
        w.state.set_focus(int(w.state.embedding.track_ids[0]))
        app.processEvents()
        assert view.wheel is not None and view.wheel.track_id == int(w.state.embedding.track_ids[0])
        assert not errors, "".join(traceback.format_exception(*errors[0]))
    finally:
        w.close()
        if "wheel ctx" in project.embeddings():
            project.delete_space("wheel ctx")


def test_tapestry_and_key_path_views(project, tmp_path):
    """The tapestry and key path views on their own: strands side by side, a click on a cell plays its
    beat and a double-click plays on, hovering one strand outlines the beat in every one, the row length
    moves a beat's cell, two measures differ; the key path's points under the mouse; PNG and SVG."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from hz441.analysis import key_path as KP
    from hz441.analysis import tapestry as T
    from hz441.analysis.portrait import scales
    from hz441.gui.tapestry_view import (KeyPathView, TapestryView, WeaveContext, beat_rect, grid_shape,
                                         key_loudness, make_weave, strand_geoms)

    app = QApplication.instance() or QApplication([])
    emb = project.load_embedding("all")
    ctx = WeaveContext(emb)
    tid = int(emb.track_ids[1])
    n = emb.rows(tid).stop - emb.rows(tid).start
    view = TapestryView()
    view.resize(900, 500)
    view.show()
    weave = make_weave(ctx, tid, T.sequential(n, 16), ["state", "loudness"])
    view.set_weave(weave, "song")
    assert [s.key for s in weave.strands] == ["state", "loudness"] and weave.strands[1].rgb.shape == (n, 3)
    assert "dB" in weave.strands[1].label and not np.allclose(weave.strands[0].rgb, weave.strands[1].rgb)
    clicks, seeks = [], []
    view.beatClicked.connect(lambda t, s, d: clicks.append((t, s, d)))
    view.beatDoubleClicked.connect(lambda t, s: seeks.append((t, s)))
    b = int(np.flatnonzero(weave.audible)[n // 2])
    geoms = view._geoms()
    assert len(geoms) == 2 and (geoms[1].x, geoms[1].y) != (geoms[0].x, geoms[0].y)
    four = make_weave(ctx, tid, T.by_parts(n, np.asarray(emb.parts[emb.rows(tid)]), 4, np.arange(n)),
                      ["state", "loudness", "key", "part"])
    for size, shape in (((2000, 300), (4, 1)), ((300, 2000), (1, 4))):   # the grid follows the area
        assert grid_shape(four, *size) == shape
    square = strand_geoms(four, 0, 0, 800, 800)
    side = max(grid_shape(four, 800, 800))
    assert side < 4 and len({g.y for g in square}) == -(-4 // min(grid_shape(four, 800, 800)))
    for a, b2 in zip(square, square[1:]):                      # same cells, not overlapping
        assert a.cw == b2.cw and (b2.y > a.y or b2.margin >= a.x + a.cw * four.layout.width)
    for g in geoms:                                            # the same beat in either strand
        pos = QPointF(g.x + (b % 16 + 0.5) * g.cw, g.y + (b // 16 + 0.5) * g.ch).toPoint()
        assert view.beat_under(pos.x(), pos.y()) == b
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pos)
    assert clicks[-1] == (tid, float(weave.times[b]), float(weave.durations[b]))
    QTest.mouseDClick(view, Qt.MouseButton.LeftButton, pos=pos)
    assert seeks[-1] == (tid, float(weave.times[b]))
    QTest.mouseMove(view, pos)
    app.processEvents()
    assert view.hover == b and "Loudness" in view.describe(b) and "State" in view.describe(b)
    view.set_playhead(float(weave.times[b]))
    view.repaint()
    wider = make_weave(ctx, tid, T.sequential(n, 17), ["state"])
    assert (wider.layout.row[b], wider.layout.col[b]) == (b // 17, b % 17) != (b // 16, b % 16)
    space = make_weave(ctx, tid, T.sequential(n, 16), ["loudness"], scale="space")
    assert not np.allclose(space.strands[0].rgb, weave.strands[1].rgb)   # the song's scale stretches
    png, svg = tmp_path / "t.png", tmp_path / "t.svg"
    view.save(str(png), size=400)
    img = QImage(str(png))
    assert img.width() == 400 and len({img.pixel(x, y) for x in range(0, 400, 5) for y in range(40, 360, 5)}) > 10
    parts = make_weave(ctx, tid, T.by_parts(n, np.asarray(emb.parts[emb.rows(tid)]), 4, np.arange(n)), ["key"])
    view.set_weave(parts, "song")
    view.set_playhead(None)
    view.hover = None
    plain = view.grab().toImage()
    view.set_playhead(float(parts.times[b]))
    marked = view.grab().toImage()
    for g in view._geoms():                                    # the outline frames the beat as drawn
        assert g.cw == int(g.cw) and g.x == int(g.x)           # whole pixels
        r = beat_rect(parts, g, b)
        x0, y0, x1, y1 = int(r.left()), int(r.top()), int(r.right()) - 1, int(r.bottom()) - 1
        if x1 - x0 < 4:                                        # small: the pixels just around it
            x0, y0, x1, y1 = x0 - 1, y0 - 1, x1 + 1, y1 + 1
        changed = {(x, y) for x in range(x0 - 3, x1 + 4) for y in range(y0 - 3, y1 + 4)
                   if plain.pixel(x, y) != marked.pixel(x, y)}
        frame = {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)
                 if x in (x0, x1) or y in (y0, y1)}
        assert changed <= frame and len(changed) >= len(frame) // 2
    view.save(str(svg), size=400)
    assert "<rect" in svg.read_text() or "<path" in svg.read_text()
    view.set_weave(None, message="nothing")
    assert view.beat_under(100, 100) is None
    view.repaint()

    kv = KeyPathView()
    kv.resize(600, 600)
    kv.show()
    sc = scales(emb)
    path = KP.key_path(emb, tid)
    kv.set_path(path, key_loudness(emb, tid, sc), sc, "song")
    clicks.clear()
    kv.beatClicked.connect(lambda t, s, d: clicks.append((t, s, d)))
    b = int(np.flatnonzero(path.valid)[len(path.times) // 2]) if path.valid.any() else None
    assert b is not None
    cx, cy, radius = kv._frame(kv.width(), kv.height())
    x, y = path.xy()[b]
    pos = QPointF(cx + radius * x, cy + radius * y).toPoint()
    got = kv.beat_under(pos.x(), pos.y())
    assert got is not None and np.hypot(*(path.xy()[got] - path.xy()[b])) < 3 / radius + 1e-9
    QTest.mouseClick(kv, Qt.MouseButton.LeftButton, pos=pos)
    assert clicks and clicks[-1][0] == tid and "Key" in kv.describe(got)
    kv.set_playhead(float(path.times[b]))
    kv.set_colour("time")
    kv.save(str(tmp_path / "k.png"), size=400)
    kv.save(str(tmp_path / "k.svg"), size=400)
    assert QImage(str(tmp_path / "k.png")).width() == 400 and "<path" in (tmp_path / "k.svg").read_text()
    view.close()
    kv.close()


def test_herbarium_of_tapestries_and_key_paths(project, monkeypatch):
    """The herbarium draws tapestries (the first measure chosen, on the space's scale) and key paths;
    Group and Turn show with tapestries; ordered by the key path's focus and by recurring rows; a click
    still focuses a song."""
    import traceback

    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from hz441.analysis import key_path as KP
    from hz441.gui.pictures import paint_key_thumb
    from hz441.gui.tapestry_view import paint_weave_thumb

    app, w, errors = _window(project, monkeypatch)
    try:
        panel = w.portraits
        w.docking.builtin["Everything"].trigger()
        for _ in range(10):
            app.processEvents()
        emb = w.state.embedding
        pick(panel.choice.view, "herbarium")
        pick(panel.choice.drawn, "tapestries")
        assert panel.options.fold.group_box.isVisible() and panel.options.fold.turn_box.isVisible() and not panel.options.portrait.ribbon.isVisible()
        grid = panel.herbarium.grid
        _settle(app, grid.done)
        assert grid.done() and grid.paint is paint_weave_thumb and len(grid.songs) == len(emb.track_ids)
        tid = int(emb.track_ids[0])
        thumb = panel.pictures["tapestry"].thumbnail()[0](tid)
        assert thumb.scale == "space" and [s.key for s in thumb.strands] == ["state"]
        assert thumb.layout.by_parts and thumb.layout.group == panel.data.wheel(tid).group
        panel.options.weave.measures.set_keys(["loudness", "brightness"])
        assert [s.key for s in grid.make(tid).strands] == ["loudness"]          # the first measure chosen
        pick(panel.options.weave.layout, "sequential")
        panel.options.weave.beats.setValue(12)
        assert grid.make(tid).layout.width == 12 and not grid.make(tid).layout.by_parts
        pick(panel.choice.drawn, "keypaths")
        _settle(app, grid.done)
        assert grid.done() and grid.paint.func is paint_key_thumb and not panel.options.fold.group_box.isVisible()
        path, loud = panel.data.key_path(tid)
        assert path.smooth == KP.SMOOTHING["chords"] and loud.shape == path.times.shape
        pick(panel.songs.order, "harmony.focus")
        values = [panel.data.key_path(t)[0].focus for t, _ in grid.songs]
        finite = [v for v in values if np.isfinite(v)]
        assert finite and finite == sorted(finite) and values[:len(finite)] == finite
        pick(panel.songs.order, "rhythm.recurring")
        rec = panel.order.values([t for t, _ in grid.songs], "rhythm.recurring")
        ok = rec[np.isfinite(rec)]
        assert len(ok) and list(ok) == sorted(ok) and ((ok >= 0) & (ok <= 1)).all()
        cw, ch = grid.cell()                                       # a click on a key path focuses its song
        first = grid.songs[0][0]
        QTest.mouseClick(grid, Qt.MouseButton.LeftButton, pos=QPoint(cw // 2, ch // 2))
        assert w.state.focus == first and grid.focus == first
        assert not errors, "".join(traceback.format_exception(*errors[0]))
    finally:
        w.close()


def test_tapestry_and_key_path_in_the_panel(project, monkeypatch, tmp_path):
    """The panel's Tapestry and Key path views: their controls shown with them (Row as groups by parts,
    as beats in sequence, Try in sequence only); the measures chosen draw one strand each; the repeat
    period and the group's multiples offered as row lengths, one chosen sets Beats a row; a click plays
    a beat; the playhead; Path and Colour; saving; the controls remembered; a context space draws both."""
    import traceback

    from PySide6.QtCore import QSettings

    from hz441.analysis import key_path as KP
    from hz441.gui.app import MainWindow

    app, w, errors = _window(project, monkeypatch)
    try:
        panel = w.portraits
        w.docking.builtin["Everything"].trigger()
        for _ in range(10):
            app.processEvents()
        emb = w.state.embedding
        tid = int(emb.track_ids[1])
        w.state.set_focus(tid)
        pick(panel.choice.view, "tapestry")
        view = panel.views["tapestry"]
        assert panel.stack.currentWidget() is view and view.isVisible()
        assert panel.options.weave.layout.isVisible() and panel.options.weave.bars.isVisible() and not panel.options.weave.beats.isVisible()
        assert panel.options.weave.measures.isVisible() and panel.options.weave.scale.isVisible() and panel.options.fold.group_box.isVisible()
        assert not panel.options.weave.suggest.isVisible() and not panel.options.portrait.ribbon.isVisible() and panel.image.save.isVisible()
        assert view.weave is not None and view.weave.track_id == tid and view.weave.layout.by_parts
        # Two measures: two strands, in the menu's order.
        panel.options.weave.measures.set_keys(["loudness", "state"])
        assert [s.key for s in view.weave.strands] == ["state", "loudness"]
        assert panel.options.weave.measures.text() == "State + 1" and QSettings().value("portraits/measures") == "state,loudness"
        panel.options.weave.measures.actions_["state"].setChecked(False)
        panel.options.weave.measures.actions_["loudness"].setChecked(False)              # the last one stays
        assert panel.options.weave.measures.keys() == ["loudness"]
        panel.options.weave.measures.set_keys(["state", "loudness"])
        # In sequence: Beats a row and Try; the repeat period offered once worked out.
        pick(panel.options.weave.layout, "sequential")
        assert panel.options.weave.beats.isVisible() and not panel.options.weave.bars.isVisible() and panel.options.weave.suggest.isVisible()
        _settle(app, lambda: w.state.chords.answer(tid) is not None)
        group = panel.data.fold(tid)[0]
        lengths = dict(panel.data.row_lengths(tid))
        assert group in lengths and lengths[group] == "a group" and 2 * group in lengths
        actions = panel.options.weave.suggest.menu().actions()
        assert any(f"{2 * group} beats" in a.text() for a in actions)
        next(a for a in actions if a.text().startswith(f"{2 * group} beats")).trigger()
        assert panel.options.weave.beats.value() == 2 * group and view.weave.layout.width == 2 * group
        panel.options.weave.beats.setValue(13)
        assert view.weave.layout.width == 13 and not view.weave.layout.by_parts
        # A click on a cell plays its beat; the playhead.
        asked = []
        w.state.excerptsRequested.connect(lambda ex, _k: asked.append(ex))
        g = view._geoms()[0]
        b = int(np.flatnonzero(view.weave.audible)[0])
        view.beatClicked.emit(*view.beat_span(b))
        assert asked and np.isclose(asked[-1][0][1], view.weave.times[b])
        assert view.beat_under(g.x + (b % 13 + 0.5) * g.cw, g.y + (b // 13 + 0.5) * g.ch) == b
        w.state.set_current_track(tid, 2.0)
        w.state.set_position(float(view.weave.times[b]))
        assert view.playhead == float(view.weave.times[b])
        pick(panel.options.weave.scale, "space")
        assert view.weave.scale == "space"
        png = tmp_path / "t.png"
        monkeypatch.setattr("hz441.gui.portraits_panel.QFileDialog.getSaveFileName", lambda *a, **k: (str(png), ""))
        panel._save()
        assert png.exists()
        # The key path: Path and Colour.
        pick(panel.choice.view, "keypath")
        kv = panel.views["keypath"]
        assert panel.stack.currentWidget() is kv and panel.options.key_path.path.isVisible() and panel.options.key_path.colour.isVisible()
        assert not panel.options.weave.layout.isVisible() and not panel.options.fold.group_box.isVisible()
        assert kv.path is not None and kv.path.track_id == tid and kv.path.smooth == KP.SMOOTHING["chords"]
        pick(panel.options.key_path.path, "sections")
        assert kv.path.smooth == KP.SMOOTHING["sections"]
        pick(panel.options.key_path.colour, "time")
        assert kv.colour == "time" and kv.playhead is not None
        kpng = tmp_path / "k.png"
        monkeypatch.setattr("hz441.gui.portraits_panel.QFileDialog.getSaveFileName", lambda *a, **k: (str(kpng), ""))
        panel._save()
        assert kpng.exists()
        # A context space draws both.
        project.fit_context_space("tapestry ctx", "all", n_components=4, n_states=8)
        w.state.invalidate()
        w.state.load_embedding("tapestry ctx")
        first = int(w.state.embedding.track_ids[0])
        w.state.set_focus(first)
        app.processEvents()
        assert kv.path is not None and kv.path.track_id == first
        pick(panel.choice.view, "tapestry")
        assert view.weave is not None and view.weave.track_id == first
        pick(panel.choice.view, "keypath")   # as it is to be remembered
        assert not errors, "".join(traceback.format_exception(*errors[0]))
        # Remembered.
        w.close()
        w2 = MainWindow(project)
        p2 = w2.portraits
        assert p2.choice.view.currentData() == "keypath" and p2.options.weave.layout.currentData() == "sequential"
        assert p2.options.weave.beats.value() == 13 and p2.options.weave.measures.keys() == ["state", "loudness"]
        assert p2.options.weave.scale.currentData() == "space" and p2.options.key_path.path.currentData() == "sections"
        assert p2.options.key_path.colour.currentData() == "time"
        w2.close()
    finally:
        w.close()
        if "tapestry ctx" in project.embeddings():
            project.delete_space("tapestry ctx")


def test_views_follow_the_walk(project, monkeypatch):
    """Follow the walk: once a piece has sounded FOLLOW_AFTER s, the Song and Portraits panels and
    Timelines' one song show its song, the playhead where the walk is in it; a song focused meanwhile
    stays until the next piece; a long song followed has no recurrence until focused; unticking or
    stopping goes back to the focused song."""
    import hz441.gui.song_panel as song_panel
    from hz441.gui.walks_panel import FOLLOW_AFTER

    app, w, errors = _window(project, monkeypatch)
    walks = w.docking.docks["walks"].widget()
    song, timelines, portraits = w.docking.docks["song"].widget(), w.docking.docks["timelines"].widget(), w.portraits
    assert walks.follow.isChecked()                                   # on by default
    w.state.set_focus(int(w.state.embedding.track_ids[0]))
    pick(walks.controls.route.start_from, "focus")
    walks.new_button.click()
    _settle(app, lambda: walks.walk is not None and not walks._planning, 20)
    walks.pause()
    assert walks.walk is not None, walks.status.text()
    pieces = [p for p in walks.walk.plan.pieces if p.length > FOLLOW_AFTER + 0.3]
    first = pieces[0]
    second = next(p for p in pieces if p.track_id != first.track_id)
    emb = w.state.embedding
    other = next(int(t) for t in emb.track_ids if t not in (first.track_id, second.track_id))
    w.state.set_focus(other)
    pick(timelines.mode, "song")

    def shown():
        return portraits.track, song.track, timelines.track

    walks._tick_now(first.at + FOLLOW_AFTER / 2)                       # too early: the focused song
    assert w.state.follow == -1 and shown() == (other,) * 3
    walks._tick_now(first.at + FOLLOW_AFTER + 0.1)
    assert w.state.follow == first.track_id and shown() == (first.track_id,) * 3
    assert portraits.views["sound"].playhead == w.state.position
    k = first.source_length / first.length if first.source_length else 1.0
    assert np.isclose(w.state.position, first.start + (FOLLOW_AFTER + 0.1) * k)
    w.state.set_focus(other)                                          # clicked: shown until the next piece
    walks._tick_now(first.at + FOLLOW_AFTER + 0.2)
    assert w.state.follow == -1 and shown() == (other,) * 3
    walks._tick_now(second.at + FOLLOW_AFTER + 0.1)
    assert shown() == (second.track_id,) * 3
    # A long song followed: no recurrence (it would hold up the walk) until it is focused.
    monkeypatch.setattr(song_panel, "FOLLOW_RECURRENCE", 0)
    walks._tick_now(first.at + FOLLOW_AFTER + 0.1)
    assert song.track == first.track_id and song.recurrence is None
    assert song.rec_info.text().startswith("recurrence: not worked out while following a walk")
    w.state.set_focus(first.track_id)
    assert song.track == first.track_id and not song.rec_info.text().startswith("recurrence: not worked out")
    # Unticked, or the walk stopped: back to the focused song.
    w.state.set_focus(other)
    walks._tick_now(second.at + FOLLOW_AFTER + 0.1)
    assert shown() == (second.track_id,) * 3
    walks.follow.setChecked(False)
    assert w.state.follow == -1 and shown() == (other,) * 3
    walks._tick_now(first.at + FOLLOW_AFTER + 0.1)
    assert w.state.follow == -1
    walks.follow.setChecked(True)
    walks._tick_now(second.at + FOLLOW_AFTER + 0.1)
    assert w.state.follow == second.track_id
    walks.stop()
    assert w.state.follow == -1 and shown() == (other,) * 3
    assert not errors, errors
    w.close()


def test_state_colours_everywhere(project, monkeypatch):
    """View › State colours: by sound by default, remembered; Distinct recolours the 3D view, the Song
    panel's state strip, the States panel and the tapestry at once; the States panel orders states
    most used first or by sound."""
    from PySide6.QtCore import QSettings

    from hz441.analysis.state_colors import by_sound, distinct
    from hz441.gui.space_view import SILENT_RGBA

    app, w, errors = _window(project, monkeypatch)
    emb, state = w.state.embedding, w.state
    k = emb.n_states
    assert state.state_colors == "sound" and w.state_color_actions["sound"].isChecked()
    assert np.allclose(state.state_palette()[:, :3], by_sound(emb.state_centers), atol=1e-6)
    view = w.docking.docks[w.docking.views[0]].widget()
    song, states = w.docking.docks["song"].widget(), w.docking.docks["states"].widget()
    panel = w.portraits
    tid = int(emb.track_ids[1])
    state.set_focus(tid)
    pick(panel.choice.view, "tapestry")
    pick(view.color_mode, "state")
    for _ in range(5):
        app.processEvents()
    rows = emb.rows(tid)
    s = emb.states[rows]
    audible = s >= 0

    def strand():
        return next(st for st in panel.views["tapestry"].weave.strands if st.key == "state").rgb

    def strip_colours():
        return {tuple(int(v) for v in c) for c in song.state_img.image[:, 0, :3]}

    def allowed():
        pal = (np.vstack([state.state_palette(), SILENT_RGBA]) * 255).astype(np.uint8)[:, :3]
        return {tuple(int(v) for v in c) for c in pal}

    assert np.allclose(view._segment_colors(rows)[audible, :3], by_sound(emb.state_centers)[s[audible]], atol=1e-6)
    assert np.allclose(strand()[audible], by_sound(emb.state_centers)[s[audible]], atol=1e-6)
    before = strip_colours()
    w.state_color_actions["distinct"].trigger()
    app.processEvents()
    assert state.state_colors == "distinct" and QSettings().value("state_colors") == "distinct"
    assert np.allclose(view._segment_colors(rows)[audible, :3], distinct(k)[s[audible]], atol=1e-6)
    assert np.allclose(strand()[audible], distinct(k)[s[audible]], atol=1e-6)
    after = strip_colours()
    assert after != before and after <= allowed()
    info = state.state_info()
    strip = states.strip.image[:, 0, :3]
    assert np.array_equal(strip, (distinct(k)[info.order] * 255).astype(np.uint8))
    pick(states.order_box, "sound")
    strip = states.strip.image[:, 0, :3]
    assert np.array_equal(strip, (distinct(k)[info.by_sound] * 255).astype(np.uint8))
    assert sorted(info.by_sound) == list(range(k)) and QSettings().value("states/order") is not None
    w.state_color_actions["sound"].trigger()
    app.processEvents()
    strip = states.strip.image[:, 0, :3]
    assert np.array_equal(strip, (state.state_palette()[info.by_sound, :3] * 255).astype(np.uint8))
    assert not errors, errors
    w.close()

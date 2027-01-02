"""The Walks panel: its options, song walks, the walk in Timelines, walks read as songs, Stop."""

import dataclasses
import json
import os

import numpy as np
import pytest

from helpers import ids_by_label, pick


def _window(project):
    """The app's window with fresh settings, and its Walks panel."""

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
    w = MainWindow(project)
    w.show()
    for _ in range(20):
        app.processEvents()
    return app, w, w.docking.docks["walks"].widget()


def _wait_planned(app, walks):
    """The walk asked for, planned; then paused."""
    import time

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and walks._planning:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    walks.pause()


def _piece(row, beats=1):
    from types import SimpleNamespace

    return SimpleNamespace(row=row, beats=beats)


def test_new_walk_button(project):
    app, w, walks = _window(project)
    walks.new_button.click()                       # used to pass Qt's 'checked' flag as the start
    for _ in range(20):
        app.processEvents()
    walks.pause()
    w.close()


def test_walks_layout(project):
    """The strip on the left, the options on the right, the groups in one column; the splitter remembered."""
    from PySide6.QtCore import QSettings

    from hz441.gui.walks_panel import COLUMNS

    app, w, walks = _window(project)
    assert walks.splitter.widget(0).isAncestorOf(walks.strip) and walks.splitter.widget(1).isAncestorOf(walks.controls)
    assert list(walks.controls.groups) == ["Songs", "Walk", "Parts", "Form", "Pieces", "Judge jumps by", "Sound", "Steering"]
    tops = [group.y() for group in walks.controls.groups.values()]
    assert tops == sorted(tops) and len(set(tops)) == len(tops)
    assert walks.strip.horizontalHeaderItem(COLUMNS.index("Junction")).toolTip().startswith("How well")
    assert walks.strip.horizontalHeaderItem(COLUMNS.index("Seam")).toolTip().startswith("How smooth")
    walks.splitter.setSizes([300, 700])
    walks.splitter.splitterMoved.emit(300, 1)
    sizes = walks.splitter.sizes()
    walks.splitter.setSizes([700, 300])               # changed, not by hand: restored as saved
    assert walks.splitter.sizes() != sizes and walks.splitter.restoreState(QSettings().value("walks/splitter"))
    app.processEvents()
    assert walks.splitter.sizes() == sizes
    w.close()


@pytest.mark.slow("the whole window, and walks")
def test_edited_options_wait_for_a_new_walk(project):
    """It is said if there is a walk; and what the options tell comes after it."""
    app, w, walks = _window(project)
    before = walks.status.text()
    walks.controls.pieces.variety.setValue(7)
    assert walks.status.text() == before
    walks.walk = object()
    walks.controls.pieces.variety.setValue(8)
    assert walks.status.text().startswith("Options changed")
    pick(walks.controls.form.which, "Flexible")
    assert walks.status.text().startswith("Song walk: Flexible")
    walks.walk = None
    w.close()


@pytest.mark.slow("the whole window, and walks")
def test_walk_from_a_beginning_to_an_end(project):
    """From the focused song's beginning to another song's end."""
    app, w, walks = _window(project)
    emb = walks.chooser.embedding()
    ids = ids_by_label(project, emb)
    w.state.set_focus(ids["quiet_intro"])
    pick(walks.controls.pieces.preset, "DJ")
    pick(walks.controls.route.start_from, "beginning")
    pick(walks.controls.route.end, "song_end")
    pick(walks.controls.route.end_song, ids["high"])
    walks.new_walk()
    _wait_planned(app, walks)
    assert walks.walk.ended
    ps = walks.walk.plan.pieces
    assert ps[0].track_id == ids["quiet_intro"] and ps[0].start == 0.0
    assert ps[-1].track_id == ids["high"] and ps[-1].row + ps[-1].beats == emb.rows(ids["high"]).stop
    w.close()


def test_walker_is_kept_for_the_next_walks(project):
    """In the same space and songs, on the space's blocks, until the chords of the songs change, or their notes are heard."""
    from hz441.blocks import PRESENT_CHORDS

    app, w, walks = _window(project)
    emb = walks.chooser.embedding()

    def walker():
        return walks.planner._walker_for(emb, project.tracks(), None, walks.planner.gen, walks.controls.options())
    first = walker()
    assert first.blocks.parts is project.walk_blocks(emb).parts and walker() is first
    pick(walks.controls.judge.score, PRESENT_CHORDS)
    w.state.partNotesRead.emit()
    fresh = walker()
    assert fresh is not first and "chords" not in fresh.blocks.parts        # built anew, and read when a walk asks
    w.state.notesHeard.emit()
    assert walker() is not fresh
    w.close()


def test_key_and_bar_of_a_piece(project):
    """What is said of a piece once the walker knows the keys and the bars: its key, the beat of its bar and the one due."""
    from types import SimpleNamespace

    from hz441.walk import Walker

    app, w, walks = _window(project)
    emb = walks.chooser.embedding()
    walker = Walker(emb, project.tracks(), project.walk_blocks(emb))
    walks.walk = SimpleNamespace(walker=walker)
    row = int(np.flatnonzero(~emb.silent)[5])
    assert walks._key_text(_piece(row)) == "" == walks._bar_text(_piece(row))            # not computed: nothing said
    walker.keys()
    assert walks._key_text(_piece(row)).startswith("Key: ")
    n = emb.n_segments
    walker._bars = (np.arange(n) % 4, np.full(n, 4), np.ones(n))
    assert walks._bar_text(_piece(8)) == "Starts on beat 1 of 4"
    assert walks._bar_text(_piece(9), _piece(2, 3)) == "Starts on beat 2 of 4, as due"
    assert walks._bar_text(_piece(9), _piece(2, 4)) == "Starts on beat 2 of 4 (beat 3 of 4 was due)"
    walker._bars[2][9] = 0.3
    assert walks._bar_text(_piece(9), _piece(2, 3)) == "Bar: not clear"
    walks.walk = None
    w.close()


def test_who_is_cut_off_by_a_jump(project):
    """What is said of a piece once the walker knows the singers: of the song left, of the one entered, or nothing where a song is
    not separated."""
    from types import SimpleNamespace

    from hz441.analysis.singers import Singers

    app, w, walks = _window(project)
    walks.walk = SimpleNamespace(walker=SimpleNamespace(_singers=None))
    assert walks._singer_text(_piece(4), _piece(0, 2)) == ""                                # not read: nothing said
    cut, known = np.full(9, -60.0), np.ones(8, bool)
    cut[[2, 5]] = -10.0
    walks.walk.walker._singers = Singers(cut, np.ones(8), known)
    text = walks._singer_text
    assert text(_piece(4), _piece(0, 2)) == "Cuts a singer off in the song before"
    assert text(_piece(5), _piece(0, 2)) == "Cuts a singer off in the song before, and comes in while somebody sings"
    assert text(_piece(5), _piece(0, 3)) == "Comes in while somebody sings"
    assert text(_piece(4), _piece(0, 3)) == "Cuts no singer off" and text(_piece(4)) == ""
    known[4] = False
    assert text(_piece(4), _piece(0, 3)) == "" and text(_piece(4), _piece(0, 2)) == "Cuts a singer off in the song before"
    walks.walk = None
    w.close()


def test_a_walk_that_lets_singers_finish(project, monkeypatch):
    """From the control to what is said of its pieces."""
    from hz441.analysis.singers import Singers

    app, w, walks = _window(project)
    n = walks.chooser.embedding().n_segments
    monkeypatch.setattr(project, "singers", lambda emb: Singers(np.full(n + 1, -60.0), np.ones(n), np.ones(n, bool)))
    pick(walks.controls.pieces.preset, "Patchwork")
    walks.controls.steering.singers.setValue(100)
    walks.new_walk(start=(int(walks.chooser.embedding().track_ids[0]), 2.0))
    _wait_planned(app, walks)
    tips = [walks.strip.item(r, 0).toolTip() for r in range(walks.strip.rowCount())]
    assert len(tips) > 2 and "singer" not in tips[0] and all("Cuts no singer off" in tip for tip in tips[1:])
    w.close()


@pytest.mark.slow("the whole window, and walks")
def test_song_walk_in_the_panel(project, tmp_path):
    """Song walks: the Form group; a form turns the palette on; planned whole, parts in the strip; a part
    re-rolled; the recipe saved and loaded back as a song walk."""
    from PySide6.QtCore import QSettings

    from hz441.gui.walks_panel import COLUMNS, PART_COL
    from hz441.song import SongWalk

    app, w, walks = _window(project)
    ids = ids_by_label(project, walks.chooser.embedding())
    assert walks.controls.groups["Form"].isAncestorOf(walks.controls.form.which) and not walks.controls.form.text_row.isVisibleTo(walks)
    w.state.set_focus(ids["low"])
    pick(walks.controls.route.start_from, "focus")
    walks.controls.steering.palette_box.setValue(0)
    pick(walks.controls.form.which, "Flexible")
    assert walks.controls.steering.palette_box.value() == 100 and walks.controls.form.text.text() == "A B x x C x x x"
    assert walks.controls.form.text_row.isVisibleTo(walks) and walks.controls.form.text.isReadOnly() and not walks.controls.route.length.isVisibleTo(walks)
    pick(walks.controls.form.which, "custom")
    assert not walks.controls.form.text.isReadOnly()
    walks.controls.form.text.setText("A x8")
    walks.controls.form._on_text()
    assert "x" in walks.status.text() and walks.controls.form.text.styleSheet()
    walks.new_walk()
    assert walks.status.text().startswith("The form cannot be read") and not walks._planning
    walks.controls.form.text.setText("A6 B6 x C6 x")
    walks.controls.form._on_text()
    assert not walks.controls.form.text.styleSheet()
    assert QSettings().value("walks/custom_form") == "A6 B6 x C6 x"
    pick(walks.controls.pieces.preset, "Wander")
    walks.new_walk()
    _wait_planned(app, walks)
    song = walks.walk
    assert isinstance(song, SongWalk) and song.order[:2] == ["A", "B"] and walks._limit() == 0
    assert not walks.strip.isColumnHidden(PART_COL) and walks.strip.rowCount() == len(song.plan.pieces)
    assert walks.strip.item(0, PART_COL).text() == "A1"
    seam = COLUMNS.index("Seam")                       # the first piece starts; the next ones have a seam
    assert walks.strip.item(0, seam).text() == "start"
    assert all(walks.strip.item(r, seam).text().endswith("%") for r in range(1, walks.strip.rowCount()))
    assert walks.status.text().startswith("Song walk in") and "fading out" in walks.status.text()
    b_row = next(k for k, p in enumerate(song.plan.pieces) if p.part == "B1")
    walks.reroll_part("B")
    _wait_planned(app, walks)
    again = walks.walk
    assert again is not song and again.rerolls == 1 and again.plan.pieces[:b_row] == song.plan.pieces[:b_row]
    recipe = str(tmp_path / "song.walk.json")
    walks.save_recipe(recipe)
    assert json.load(open(recipe))["song"]["form"] == "A6 B6 x C6 x"
    pick(walks.controls.form.which, "free")
    walks.load_recipe(recipe)
    walks.pause()
    loaded = walks.walk
    assert isinstance(loaded, SongWalk) and loaded.order == again.order and walks.controls.form.which.currentData() == "custom"
    assert walks.controls.form.text.text() == "A6 B6 x C6 x" and walks.strip.rowCount() == len(again.plan.pieces)
    w.close()
    QSettings().clear()


@pytest.mark.slow("the whole window, and a walk's sound analysed")
def test_walk_in_timelines(project):
    """The walk in Timelines: published by the Walks panel, drawn on its own clock, its own tracks; the
    playhead follows the walk, a click seeks it; per frame; redrawn for a new walk, gone with Stop."""
    import time

    from PySide6.QtCore import QSettings

    from hz441.gui.walks_panel import PART_COL
    from hz441.song import SongWalk

    app, w, walks = _window(project)
    w.state.set_focus(ids_by_label(project, walks.chooser.embedding())["low"])
    pick(walks.controls.route.start_from, "focus")
    pick(walks.controls.pieces.preset, "Wander")
    pick(walks.controls.form.which, "custom")
    walks.controls.form.text.setText("A6 B6 x C6 x")
    walks.controls.form._on_text()
    walks.new_walk()
    _wait_planned(app, walks)
    song = walks.walk
    assert isinstance(song, SongWalk)
    assert len(w.state.walk_pieces) == len(song.plan.pieces)
    tl = w.docking.docks["timelines"].widget()
    song_tracks = tl.keys()
    pick(tl.mode, "walk")
    app.processEvents()
    assert tl.keys()[:3] == ["walk:songs", "walk:parts", "walk:junction"] and tl.list_box.isVisibleTo(tl)
    assert len(tl.plots) == len(tl.keys()) and tl.title.text().startswith("Song walk")
    assert tl.duration == pytest.approx(song.length)
    tl._add_track("walk:palette")
    assert QSettings().value("timelines/walk_tracks")[-1] == "walk:palette"
    walks.seek(song.length / 2)
    app.processEvents()
    assert w.state.walk_time == pytest.approx(song.length / 2)
    assert tl.playheads[0].isVisible() and tl.playheads[0].value() == pytest.approx(song.length / 2)
    text = tl._describe_x(song.length / 2, 0.5)
    assert "piece" in text and any(p.part in text for p in song.plan.pieces)
    tl._seek_at(1.0, 0.5)
    app.processEvents()
    assert w.state.walk_time == pytest.approx(1.0)
    walks.pause()
    # Per frame: every piece analysed on its own (excerpts), redrawn as they come.
    pick(tl.resolution, "frame")
    app.processEvents()
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and "analysing" in tl.info.text():
        app.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        app.processEvents()
    assert "per frame" in tl.info.text() and "analysing" not in tl.info.text(), tl.info.text()
    pick(tl.resolution, "beat")
    pick(tl.mode, "song")     # each mode keeps its own tracks
    assert tl.keys() == song_tracks
    pick(tl.mode, "walk")
    assert tl.keys()[-1] == "walk:palette"
    pick(walks.controls.form.which, "free")
    walks.new_walk()
    _wait_planned(app, walks)
    assert not isinstance(walks.walk, SongWalk) and walks.strip.isColumnHidden(PART_COL)
    walks.pause()
    for _ in range(5):
        app.processEvents()
    assert tl.title.text().startswith("Walk ·")                # redrawn for the new walk
    walks.stop()                                               # (a plan on its way is dropped)
    app.processEvents()
    assert tl.title.text().startswith("No walk") and not tl.plots
    pick(tl.mode, "song")
    w.close()
    QSettings().clear()


@pytest.mark.slow("the whole window, and walks")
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
    pick(walks.controls.route.start_from, "focus")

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


@pytest.mark.slow("the whole window, and walks")
def test_walk_stop(project, monkeypatch):
    """Stop ends the walk: nothing planned, played or drawn, and the song it made current released (so
    the 3D views stop drawing its trajectory), unless something else has played since."""
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    QSettings().clear()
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
    # End of a song with no song chosen and none focused: the walk ends with the song it starts in
    # (a Ctrl+click still walks), for a free walk and a song walk alike.
    w.state.set_focus(-1)
    w.state.set_shown([])
    pick(walks.controls.route.end, "song_end")
    walks.controls.route.end_song.setCurrentIndex(max(0, walks.controls.route.end_song.findData(-1)))
    said = []
    monkeypatch.setattr(walks, "_show_status", lambda text, show=walks._show_status: (said.append(text), show(text)))
    for form in ("free", "structure"):
        pick(walks.controls.form.which, form)
        said.clear()
        started((tid, 2.0))
        assert any(f"ending with the end of {w.state.label(tid)}" in text for text in said), said
        walks.stop()
    w.close()
    QSettings().clear()


@pytest.fixture
def in_parts(project, tmp_path, monkeypatch):
    """The test songs separated by a made-up engine (`test_parts.Shares`), with chords and bars made up too."""
    from test_parts import Shares

    from hz441.audio import load_audio
    from hz441.parts import PARTS, SAMPLE_RATE
    from hz441.parts.scnet import separate_blocks
    from hz441.parts_walk import Material

    store = type(project.parts)(tmp_path)
    monkeypatch.setattr(project, "parts", store)
    for tid, track in project.tracks().items():
        x = load_audio(track.path, SAMPLE_RATE, stereo=True)
        store.save(tid, separate_blocks(Shares(), x), x, {})

    def material(emb, tracks, sel=0):
        n, songs, rng = emb.n_segments, len(emb.track_ids), np.random.default_rng(0)
        at = np.concatenate([np.arange(k) for k in np.diff(emb.offsets)])
        chances = np.full((n, 25), 0.01, np.float32)
        chances[np.arange(n), at // 4 % 4] = 0.76
        return Material(np.asarray(emb.offsets), np.asarray(emb.track_ids), np.asarray(emb.times, float),
                        np.asarray(emb.durations, float), ~np.asarray(emb.silent), chances, at % 4, np.full(n, 4), np.ones(n),
                        {part: np.full(n, -10.0, np.float32) for part in PARTS}, {"voice": np.full(n, -60.0, np.float32)},
                        rng.normal(size=(n, 2)),
                        np.full(songs, -20.0), np.zeros(songs), np.ones(songs, bool))
    monkeypatch.setattr(project, "parts_material", material)
    return project


@pytest.mark.slow("the whole window, and a walk played, exported and planned again")
def test_walk_mixing_parts(in_parts, tmp_path):
    """Mix parts: planned, shown as lanes, played by a stream of its own, followed by the views, exported, saved and
    loaded."""
    import soundfile as sf
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from hz441.audition import SR
    from hz441.parts import PARTS

    project = in_parts
    app, w, walks = _window(project)
    ids = ids_by_label(project, project.load_embedding("all"))

    pick(walks.controls.parts.mix, "patchwork")
    walks.controls.pieces.piece.setValue(2.0)
    walks.controls.parts.keys.setValue(1)

    # A walk of a minute.
    pick(walks.controls.route.length, 60)
    walks.controls.pieces.no_repeat.setValue(1)
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    assert walks._mixed(), walks.status.text()
    assert walks.strips.currentWidget() is walks.lanes and walks.stream is walks.parts_stream
    assert "Patchwork of parts in all, of 1:00" in walks.status.text() and "can be mixed" in walks.status.text()
    plan = walks.walk.plan
    assert set(plan.lanes) == set(PARTS) and plan.track_id == ids["low"]
    lead = plan.lanes["rest"]
    assert w.state.walk_pieces == lead.pieces
    # Playing on, it is planned to its end, and the views follow the rest.
    for t in np.arange(0, 70, 5.0):
        walks.seek(t)
        walks._tick()
        _wait_planned(app, walks)
    assert walks.walk.ended and abs(plan.length - 60) < 2
    walks.seek(20.0)
    piece = lead.piece_at(20.0)
    assert w.state.current_track == piece.track_id and w.state.walk_index == lead.pieces.index(piece)
    assert len(w.state.walk) == len(lead.pieces)
    assert w.state.position == pytest.approx(piece.start + (20 - piece.at) * piece.source_length / piece.length, abs=1e-3)
    for part, p in plan.sounding(20.0).items():
        assert project.label(p.track_id) in walks.lanes.words.text(), part
    walks.stream.prefetch(wait=True)
    block = walks.stream.render(SR // 2)
    assert block.dtype == np.float32 and np.abs(block).max() > 0.01

    # The lanes: a click plays from there; the wheel zooms and moves; a piece's description.
    view = walks.lanes.view
    walks.lanes.resize(420, 300)
    app.processEvents()
    view.horizontalScrollBar().setValue(0)
    y = int(view.lane_rect("voice").center().y())
    x = int(view.x_of(10.0))
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=QPointF(x, y).toPoint())
    assert walks.playing and view.time == pytest.approx(10.0, abs=0.3)
    walks.pause()
    p = view.piece_at(QPointF(x, y).toPoint())
    assert p is plan.lanes["voice"].piece_at(view.time_at(x)) and project.label(p.track_id) in view.describe(p)
    assert view.piece_at(QPointF(2, y).toPoint()) is None

    def wheel(steps, mods=Qt.KeyboardModifier.NoModifier):
        QApplication.sendEvent(view.viewport(), QWheelEvent(
            QPointF(200, y), QPointF(view.viewport().mapToGlobal(QPointF(200, y).toPoint())), QPointF(0, 0).toPoint(),
            QPointF(0, 120 * steps).toPoint(), Qt.MouseButton.NoButton, mods, Qt.ScrollPhase.NoScrollPhase, False))
    before = view.scale, view.time_at(200)
    wheel(-3, Qt.KeyboardModifier.ShiftModifier)
    assert view.time_at(200) > before[1]
    under = view.time_at(200)
    wheel(2)
    assert view.scale > before[0] and view.time_at(200) == pytest.approx(under, abs=0.2)
    # It keeps up with the playhead, unless moved away from it.
    walks.seek(0.0)
    view.horizontalScrollBar().setValue(0)
    for t in np.arange(0, 50, 0.5):
        view.set_time(t)
        assert view.gutter - 1 <= view.x_of(t) <= view.viewport().width()
    view.horizontalScrollBar().setValue(0)
    view.set_time(50.5)
    assert view.horizontalScrollBar().value() == 0
    assert not view.grab().isNull()

    # Kept: a file, a recipe, played again as it was.
    out = tmp_path / "walk.wav"
    walks.export_to(str(out))
    walks._export_pool.submit(lambda: None).result(60)
    app.processEvents()
    assert sf.info(out).duration == pytest.approx(plan.length, abs=0.01) and "Saved" in walks.status.text()
    recipe = tmp_path / "walk.walk.json"
    walks.save_recipe(str(recipe))
    rows = [(p.lane, p.row, p.at) for p in plan.pieces]
    pick(walks.controls.parts.mix, "off")
    walks.load_recipe(str(recipe))
    app.processEvents()
    walks.pause()
    assert walks.controls.parts.mix.currentData() == "patchwork" and [(p.lane, p.row, p.at) for p in walks.walk.plan.pieces] == rows
    assert "from a recipe" in walks.status.text() and walks.walk.ended
    piece = walks.walk.plan.lanes["bass"].pieces[1]             # (a piece can be taken out of it, too)
    walks.remove_part(piece)
    assert piece not in walks.walk.plan.lanes["bass"].pieces

    # Back to a walk of whole songs; then nothing separated.
    pick(walks.controls.parts.mix, "off")
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    assert walks.stream is walks.whole_stream and walks.strips.currentWidget() is walks.strip and walks.strip.rowCount()
    pick(walks.controls.parts.mix, "handover")
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    assert "Handover" in walks.status.text(), walks.status.text()
    project.delete_work(list(project.tracks()), ["parts"])
    w.state.partsChanged.emit()
    walks.new_walk(start=(ids["low"], 1.0))
    assert "No song is separated" in walks.status.text()
    w.close()


@pytest.mark.slow("the whole window, and a walk played and exported")
def test_a_walk_with_a_lane_more(in_parts, tmp_path, monkeypatch):
    """A second singer beside the first four lanes: planned, seen, played, set in the Mixer, written to a file, saved and opened."""
    import dataclasses

    import soundfile as sf

    from helpers import click
    from hz441.gui.walk_controls import WalkControls
    from hz441.lanes import Added
    from hz441.parts import PARTS

    project, options = in_parts, WalkControls.options
    app, w, walks = _window(project)
    monkeypatch.setattr(WalkControls, "options", lambda self: dataclasses.replace(options(self), mix_more=(Added("fifth", ("voice",), "second"),)))
    pick(walks.controls.parts.mix, "patchwork")
    walks.controls.pieces.piece.setValue(2.0)
    walks.controls.pieces.no_repeat.setValue(1)
    pick(walks.controls.route.length, 60)
    walks.new_walk(start=(ids_by_label(project, project.load_embedding("all"))["low"], 1.0))
    for t in range(0, 70, 10):
        _wait_planned(app, walks)
        walks.seek(t)
        walks._tick()
    plan, stream, rows = walks.walk.plan, walks.parts_stream, w.mixers.lanes.rows
    mine = plan.lanes["fifth"].pieces
    assert walks.walk.ended and tuple(plan.lanes) == tuple(stream.lanes) == (*PARTS, "fifth") and mine, walks.status.text()
    assert rows.names == ("fifth", "voice", "rest", "bass", "drums") and rows.rows["fifth"].text.text() == "Voice 2"
    at = mine[0].at + mine[0].length / 2
    walks.seek(at)
    stream.prefetch(wait=True)
    stream.render(8192)
    assert stream.loudness(at + 0.1)["fifth"] > 0 and project.label(mine[0].track_id) in walks.lanes.words.text()

    def export(name):
        walks.export_to(str(tmp_path / name))
        walks._export_pool.submit(lambda: None).result(60)
        app.processEvents()
        return sf.read(tmp_path / name)[0]
    whole = export("whole.wav")
    click(rows.rows["fifth"].off)
    assert stream.gains["fifth"] == 0 and np.abs(export("without.wav") - whole).max() > 0.01
    walks.save_recipe(str(tmp_path / "walk.walk.json"))
    walks.load_recipe(str(tmp_path / "walk.walk.json"))
    app.processEvents()
    walks.pause()
    assert [(p.row, p.at) for p in walks.walk.plan.lanes["fifth"].pieces] == [(p.row, p.at) for p in mine] and stream.gains["fifth"] == 1
    w.close()


@pytest.mark.slow("the whole window, and walks")
def test_the_lanes_of_a_walk_in_the_mixer(in_parts, tmp_path):
    """While a walk that mixes parts plays, the Mixer has its lanes: moved with the mouse they are heard, seen in the walk's
    picture and written to a file. Every walk begins with all at full."""
    from types import SimpleNamespace

    import soundfile as sf

    from helpers import click, drag
    from hz441.mix import Sliders
    from hz441.parts import PARTS
    from hz441.parts_walk import PartsPlan
    from hz441.shadow import ShadowPlan
    from hz441.walk import WalkOptions

    project = in_parts
    app, w, walks = _window(project)
    w.resize(1600, 900)
    ids = ids_by_label(project, project.load_embedding("all"))
    dock, mixer, stream = w.docking.docks["mixer"], walks.mixer, walks.parts_stream
    page = w.mixers.lanes
    pick(walks.controls.parts.mix, "patchwork")
    walks.controls.pieces.piece.setValue(2.0)
    walks.controls.pieces.no_repeat.setValue(1)
    pick(walks.controls.route.length, 60)

    def walk():
        walks.new_walk(start=(ids["low"], 1.0))
        _wait_planned(app, walks)

    assert walks.mixer_button.isHidden()
    walk()
    assert not walks.mixer_button.isHidden() and w.mixers.currentWidget() is page      # (it played, for a moment)
    assert dock.isAutoHide()
    w.docking.docks["walks"].toggleView(True)
    w.docking.show_beside_views("walks", below=True)
    app.processEvents()
    click(walks.mixer_button)
    for _ in range(10):
        app.processEvents()
    assert not dock.isAutoHide() and page.isVisible() and page.rows.names == ("voice", "rest", "bass", "drums")
    assert dock.dockAreaWidget().width() >= 300
    click(page.rows.rows["voice"].off)
    drag(page.rows.rows["drums"].fader, 60)
    assert stream.gains["voice"] == 0 and stream.gains["drums"] == pytest.approx(0.216, abs=0.02)
    assert walks.lanes.view.silent == {"voice"}
    walks.seek(5.0)
    stream.prefetch(wait=True)
    assert np.abs(stream.render(8192)).max() > 0.01 and stream.loudness(5.1)["voice"] == 0 < stream.loudness(5.1)["rest"]

    def export(name):
        walks.export_to(str(tmp_path / name))
        told = walks.status.text()
        walks._export_pool.submit(lambda: None).result(60)
        app.processEvents()
        return told, sf.read(tmp_path / name)[0]

    told, as_set = export("set.wav")
    assert "its lanes as they are set in the Mixer" in told
    click(page.full)
    told, whole = export("whole.wav")
    assert "Mixer" not in told and len(as_set) == len(whole) and 0 < np.std(as_set) < 0.98 * np.std(whole)
    assert walks.lanes.view.silent == frozenset()

    # A piece in the place of another, and the walk goes on as it is set; a new one begins at full.
    click(page.rows.rows["bass"].off)
    walks.remove_part(walks.walk.plan.lanes["bass"].pieces[1])
    assert mixer.gains["bass"] == 0
    walk()
    assert mixer.sliders == Sliders() and set(stream.gains.values()) == {1.0} and mixer.plan is walks.walk.plan
    assert page.isVisible() and walks.lanes.view.silent == frozenset()

    # A song in the player: its own mixer. The walk again: its lanes. Stopped, or a walk of whole songs: none.
    w.player.play_at(ids["high"], 1.0)
    assert w.mixers.currentWidget() is w.mixers.song and w.mixers.song.track == ids["high"]
    walks.play()
    assert w.mixers.currentWidget() is page and not w.player.playing
    w.state.set_focus(ids["low"])                               # while it plays, a song is only looked at
    assert w.mixers.currentWidget() is page
    chooser = w.transport.part
    chooser.setCurrentIndex(chooser.findData("mix"))
    chooser.activated.emit(chooser.currentIndex())
    assert w.mixers.currentWidget() is w.mixers.song and w.mixers.song.isVisible()
    click(walks.mixer_button)
    assert w.mixers.currentWidget() is page and page.isVisible()
    walks.stop()
    assert w.mixers.currentWidget() is w.mixers.song and walks.mixer_button.isHidden() and mixer.plan is None
    walk()
    assert w.mixers.currentWidget() is page
    pick(walks.controls.parts.mix, "off")
    walk()
    assert w.mixers.currentWidget() is w.mixers.song and walks.mixer_button.isHidden() and mixer.plan is None

    # Nor one that has nowhere to go.
    walks.walk = None                                           # (as while a new one is planned)
    empty = PartsPlan({part: ShadowPlan(ids["low"], WalkOptions(mix="patchwork")) for part in PARTS})
    walks._on_planned(walks.planner.gen, SimpleNamespace(plan=empty), [], "")
    assert "Nowhere to go" in walks.status.text() and mixer.plan is None and walks.mixer_button.isHidden()
    w.close()


@pytest.mark.slow("the whole window, and walks")
def test_who_plays_in_a_walk(in_parts, monkeypatch):
    """A piano for the harmony, chosen by name: planned, named in the lanes, their menu and the status, heard. An organ, which no
    song has there: the walk ends, and says why."""
    import shutil

    from hz441.gui import walks_panel

    project = in_parts
    store, whole = project.parts, project.parts_material
    for tid in store.ids():
        shutil.copy(store.sound(tid, "rest"), store.sound(tid, "piano"))
    monkeypatch.setattr(store, "instruments", lambda tid: ("piano", "organ", "left"))

    def material(emb, tracks, sel=0):
        m = whole(emb, tracks, sel)
        return dataclasses.replace(m, level=m.level | {"piano": m.level["rest"]}, edge=m.edge | {"piano": m.edge["voice"]})
    monkeypatch.setattr(project, "parts_material", material)
    app, w, walks = _window(project)
    ids = ids_by_label(project, project.load_embedding("all"))
    parts = walks.controls.parts
    pick(parts.mix, "patchwork")
    walks.controls.pieces.piece.setValue(2.0)
    walks.controls.pieces.no_repeat.setValue(1)
    parts.keys.setValue(1)
    pick(parts.who, "winds")
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    first, *later = walks.walk.plan.lanes["rest"].pieces
    assert first.source == "rest" and later and {p.source for p in later} == {"piano"}, walks.status.text()
    others = len(ids) - 1
    assert f"; {others} others can carry the harmony, 0 the tune" in walks.status.text(), walks.status.text()
    walks.seek(later[0].at + 0.5)
    walks._tick()
    assert "Harmony" in walks.lanes.words.text() and "piano, from" in walks.lanes.words.text()
    walks.stream.prefetch(wait=True)
    assert np.abs(walks.stream.render(8192)).max() > 0.01

    menus = []

    class Menu(walks_panel.QMenu):
        def exec(self, _at):
            menus.append([a.toolTip() for a in self.actions()])
    monkeypatch.setattr(walks_panel, "QMenu", Menu)
    walks._lanes_menu(later[0], None)
    assert any("Another song's harmony in its place" in tip for tip in menus[0]) and "No harmony while it would last; nothing else moves" in menus[0]
    walks._on_found(walks.planner.gen, walks.walk, later[0], None)
    assert walks.status.text() == "No other harmony fits there."

    pick(parts.who, "own")
    parts.band.show_band(dict(mix_harmony="organ", mix_tune="voice", mix_drums="drums"))
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    assert walks.walk.short and "it ends there: no other song can carry the harmony" in walks.status.text(), walks.status.text()
    assert "; 0 others can carry the harmony" in walks.status.text()
    pick(parts.who, "parts")
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    assert "carry" not in walks.status.text() and "Rest" in walks.lanes.words.text(), walks.status.text()
    w.close()


@pytest.mark.slow("the whole window, and walks")
def test_walk_mixing_parts_endless(in_parts, monkeypatch):
    """Without a length it grows as it plays; a new option waits for the next walk; Stop clears the lanes; a start that
    cannot be mixed says why."""

    project = in_parts
    app, w, walks = _window(project)
    ids = ids_by_label(project, project.load_embedding("all"))
    pick(walks.controls.parts.mix, "patchwork")
    walks.controls.pieces.piece.setValue(2.0)
    walks.controls.pieces.no_repeat.setValue(1)
    pick(walks.controls.route.length, 0)
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    first, wide = walks._planned(), walks.lanes.view.horizontalScrollBar().maximum()
    assert not walks.walk.ended and "endless" in walks.status.text(), walks.status.text()
    for _ in range(3):
        walks.seek(walks._planned() - 1.0)
        walks._tick()
        _wait_planned(app, walks)
    assert walks._planned() > first + 30 and walks.lanes.view.horizontalScrollBar().maximum() > wide
    assert w.state.walk_pieces == walks._lead().pieces                 # (the rest's, for Timelines)

    # Off, with the walk still there: it stays a walk that mixes parts until the next one.
    pick(walks.controls.parts.mix, "off")
    walks.seek(3.0)
    walks._tick()
    assert walks._mixed() and walks.strips.currentWidget() is walks.lanes and walks.stream is walks.parts_stream
    pick(walks.controls.parts.mix, "patchwork")
    # The tempo and the waypoints of ordinary walks do not come in.
    assert walks.walk.options.mix == "patchwork" and not walks.controls.sound.tempo.isVisibleTo(walks)

    walks.stop()
    assert walks.walk is None and w.state.walk_pieces == [] and walks.lanes.view.plan is None and not walks.lanes.words.text()
    assert not walks.save_action.isEnabled() and w.state.current_track == -1

    # One of the songs cannot be mixed: as a start it says why, and the walk goes round it.
    whole = project.parts_material
    emb = project.load_embedding("all")

    def lacking(emb, tracks, sel=0):
        m = whole(emb, tracks, sel)
        return dataclasses.replace(m, ready=np.asarray(emb.track_ids) != ids["high"])
    monkeypatch.setattr(project, "parts_material", lacking)
    walks.planner._forget_material()
    walks.new_walk(start=(ids["high"], 1.0))
    _wait_planned(app, walks)
    assert walks.walk is None and "not separated into parts" in walks.status.text(), walks.status.text()
    assert "Unfit" not in walks.status.text() and ids["high"] in emb
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    assert ids["high"] not in walks.walk.plan.songs() and "1 are not separated" in walks.status.text(), walks.status.text()
    w.close()


@pytest.mark.slow("the whole window, and the sound of each lane analysed")
def test_walk_mixing_parts_in_timelines(in_parts):
    """Timelines over a walk that mixes parts: each part's tracks from its own lane, the rest from the walk's own sound; a
    piece re-rolled and one removed in the lanes."""
    import time

    from hz441.analysis.mixed_walk import from_sound
    from hz441.analysis.parts import FLOOR, PLAYS
    from hz441.parts import PARTS

    project = in_parts
    app, w, walks = _window(project)
    emb = project.load_embedding("all")
    ids = ids_by_label(project, emb)
    pick(walks.controls.parts.mix, "patchwork")
    walks.controls.pieces.piece.setValue(2.0)
    walks.controls.pieces.no_repeat.setValue(1)
    pick(walks.controls.route.length, 60)
    walks.new_walk(start=(ids["low"], 1.0))
    _wait_planned(app, walks)
    for t in np.arange(0, 70, 5.0):                                # planned to its end
        walks.seek(t)
        walks._tick()
        _wait_planned(app, walks)
    walks.seek(0.0)
    tl = w.docking.docks["timelines"].widget()
    pick(tl.mode, "walk")
    pick(tl.preset, "Walk of mixed parts")
    tl._preset_chosen(0)

    def analysed():
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and ("analysing" in tl.info.text() or tl._walk_redraw.isActive()):
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert "analysing" not in tl.info.text(), tl.info.text()
    analysed()
    plan = walks.walk.plan
    assert "mixes parts" in tl.title.text() and tl.duration == pytest.approx(plan.length)
    assert len(tl.plots) == len(tl.keys()) == 7 and tl.images

    def series(key, per_frame=False):
        from hz441.analysis.mixed_walk import mixed_series
        got, _n = w.state.heard.get(w.state.walk_parts, 0.0)
        return mixed_series(key, w.state.walk_parts, tl._walk_context, w.state.embedding, got, per_frame)
    # Each lane's songs, beat by beat; the levels as they are heard.
    s = series("walk:songs")
    for i, part in enumerate(PARTS):
        for t, tid in zip(s.times, s.values[:, i]):
            assert plan.lanes[part].piece_at(t + 0.01).track_id == tid
    level = series("part:drums").values
    assert len(level) == len(s.times) and np.isfinite(level).all() and level.max() > FLOOR
    river = series("river")
    assert river.rows == ["drums", "bass", "rest", "voice"] and river.values.shape == (len(s.times), 4)
    assert np.allclose(river.values[:, 0], np.where(level > PLAYS, 10 ** (level / 20), 0), atol=1e-5)
    # From the sound: a value for every beat, and per frame; the states are the space's.
    loud = series("measure:loudness")
    assert np.isfinite(loud.values).all() and len(loud.values) == len(s.times) and from_sound("measure:loudness")
    fine = series("spectrogram", per_frame=True)
    assert fine.per_frame and np.isfinite(fine.values).all() and fine.times[-1] == pytest.approx(plan.length, abs=0.05)
    states = series("states").values
    assert (states < w.state.embedding.n_states).all() and (states >= 0).any()
    # The walk's beats are those of the song that carries the harmony, and so is its tempo.
    lead = [p for p in plan.lanes["rest"].pieces if p.at < plan.length]
    assert np.allclose(s.times, plan.when(np.arange(len(s.times)))) and len(set(np.diff(s.times).round(6))) > 1
    bpm = np.concatenate([60 / np.diff(p.marks) for p in lead])[:len(s.times)]
    assert np.allclose(series("walk:tempo").values, bpm, rtol=1e-4)
    # The mouse over a lane names its song.
    p = plan.lanes["voice"].piece_at(5.0)
    text = tl._describe_x(5.0, 0.5, "walk:songs")
    assert "Voice" in text and project.label(p.track_id) in text
    assert "Drums" in tl._describe_x(5.0, 3.5, "walk:songs") and "Bass" in tl._describe_x(5.0, 0.0, "bass_note")
    tl._set_tracks(["river"])
    tl._draw()
    lane = tl._shapes["river"].drawn.at(5.0, 0.5, 0.1)
    assert lane >= 0 and PARTS[lane].capitalize().replace("Rest", "The rest") in tl._describe_x(5.0, 0.5, "river")
    pick(tl.preset, "Walk of mixed parts")
    tl._preset_chosen(0)
    pick(tl.resolution, "frame")
    analysed()
    assert "per frame" in tl.info.text()
    pick(tl.resolution, "beat")

    # Another piece in the place of one: only that lane changes, here and in the other panels.
    others = {part: list(plan.lanes[part].pieces) for part in PARTS}
    old = plan.lanes["rest"].pieces[1]
    assert not walks._why_not_another(old) and walks._why_not_another(plan.lanes["rest"].pieces[0])
    judged = []                                                 # (what came of its wishes, told anew after each change)
    walks.walk.judge = lambda: judged.append([p.at for p in walks.walk.plan.lanes["drums"].pieces])
    walks.reroll_piece(old)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and plan.lanes["rest"].pieces[1] is old:
        app.processEvents()
        time.sleep(0.01)
    new = plan.lanes["rest"].pieces[1]
    assert new is not old and new.track_id != old.track_id and new.at == old.at
    assert all(plan.lanes[part].pieces == others[part] for part in ("drums", "bass", "voice"))
    assert w.state.walk_pieces[1] is new and w.state.walk_parts.lanes["rest"].pieces[1] is new
    assert walks.stream.lanes["rest"].plan is plan.lanes["rest"]
    walks.seek(new.at + 0.5)
    walks._tick()
    assert w.state.current_track == new.track_id and project.label(new.track_id) in walks.lanes.words.text()
    # None in the place of one: the walk is as long, its lane silent there.
    length, gone = plan.length, plan.lanes["drums"].pieces[1]
    walks.remove_part(gone)
    assert plan.length == pytest.approx(length) and plan.lanes["drums"].piece_at(gone.at + 0.1) is None
    assert [gone.at in starts for starts in judged] == [True, False]
    analysed()
    k = gone.on
    assert (series("walk:songs").values[k:k + gone.beats, 0] == -1).all() and (series("part:drums").values[k:k + gone.beats] == FLOOR).all()
    walks.stop()
    app.processEvents()
    assert tl.title.text().startswith("No walk") and w.state.walk_parts is None
    pick(tl.mode, "song")
    w.close()

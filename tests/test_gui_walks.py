"""The Walks panel: walks read as songs, Stop."""

import os

import numpy as np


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


def test_walk_stop(project, monkeypatch):
    """Stop ends the walk: nothing planned, played or drawn, and the song it made current released (so
    the 3D views stop drawing its trajectory), unless something else has played since."""
    import sys
    import time
    import traceback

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
    # End of a song with no song chosen and none focused: the walk ends with the song it starts in
    # (a Ctrl+click still walks), for a free walk and a song walk alike.
    w.state.set_focus(-1)
    w.state.set_shown([])
    walks.end.setCurrentIndex(walks.end.findData("song_end"))
    walks.end_song.setCurrentIndex(max(0, walks.end_song.findData(-1)))
    said = []
    monkeypatch.setattr(walks, "_show_status", lambda text, show=walks._show_status: (said.append(text), show(text)))
    for form in ("free", "structure"):
        walks.form.setCurrentIndex(walks.form.findData(form))
        said.clear()
        started((tid, 2.0))
        assert any(f"ending with the end of {w.state.label(tid)}" in text for text in said), said
        walks.stop()
    assert not errors, "".join(traceback.format_exception(*errors[0]))
    w.close()
    QSettings().clear()

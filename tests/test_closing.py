"""Closing the window while something plays: the panels are deleted a moment before the rest, and nothing may speak to them then."""

import sys
import time

import pytest

from helpers import ids_by_label


@pytest.fixture
def window(project, monkeypatch, tmp_path):
    """The window, one of its songs separated, and what goes wrong in Qt's slots."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from hz441.audio import load_audio
    from hz441.gui.app import MainWindow
    from hz441.mix import SR
    from hz441.parts.store import PartsStore
    from test_parts import save_with_instruments

    app = QApplication.instance() or QApplication([])
    app.setOrganizationName("441hz-tests")
    app.setApplicationName("441Hz")
    QSettings().clear()
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda _kind, exc, _trace: errors.append(str(exc)))
    monkeypatch.setattr(project, "parts", PartsStore(tmp_path))
    w = MainWindow(project)
    w.show()
    for _ in range(20):
        app.processEvents()                 # its first jobs begin; a song separated later has no notes read, so no job runs
    wait(app, lambda: not w.jobs.busy)
    w.songs = ids_by_label(project, w.state.embedding)
    tid = w.songs["mixed"]
    save_with_instruments(project.parts, tid, load_audio(project.tracks()[tid].path, SR, stereo=True))
    w.state.partsChanged.emit()
    yield app, w, errors
    QSettings().clear()


def wait(app, until, seconds=15.0):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "did not happen"
        app.processEvents()
        time.sleep(0.002)


def song(app, w):
    w.state.request_seek(w.songs["mixed"], 1.0)
    wait(app, lambda: w.player.playing and w.player.sound.settled)


def mix(app, w):
    from hz441.gui.player import MIX

    w.player.set_part(MIX)
    song(app, w)
    assert w.player.sound is w.player.stream


def tour(app, w):
    """In the pause between two excerpts."""
    w.player.play_excerpts([(w.songs["mixed"], 0.5, 0.7), (w.songs["high"], 1.0, 6.0)], key="k")
    wait(app, lambda: w.player._gap)


@pytest.mark.parametrize("playing", [song, mix, tour])
def test_while_it_plays(window, playing):
    import shiboken6
    from PySide6.QtCore import QTimer

    app, w, errors = window
    playing(app, w)
    portraits = w.docking.docks["portraits"].widget()
    try:
        assert not errors and not w.jobs.busy               # (with a job at work, the window would ask)
        quits = app.quitOnLastWindowClosed()
        app.setQuitOnLastWindowClosed(False)
        QTimer.singleShot(0, w.close)
        QTimer.singleShot(700, app.quit)                    # (a tour's pause lasts 0.4 s)
        app.exec()                                          # a real loop: without one nothing is deleted late
        app.setQuitOnLastWindowClosed(quits)
        assert not shiboken6.isValid(portraits)             # the panels are gone, and the player is not
        assert shiboken6.isValid(w.player) and not w.player.playing
    finally:
        shiboken6.delete(w)
    assert not errors

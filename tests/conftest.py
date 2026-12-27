"""Test session set-up: settings kept apart from the user's, and from other test processes.

The tests store their settings under the organisation `441hz-tests` and clear them freely. Pointing
`XDG_CONFIG_HOME` at a fresh temporary folder before Qt reads it gives every test process (each
pytest-xdist worker runs one) a settings store of its own, so parallel workers do not clear each
other's settings, and nothing is written under the user's ~/.config.
"""

import faulthandler
import gc
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_CONFIG = tempfile.mkdtemp(prefix="441hz-tests-config-")
os.environ["XDG_CONFIG_HOME"] = _CONFIG
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("HZ441_SILENT", "1")      # nothing is heard on the speakers (HZ441_SILENT= to listen)

# Run in parallel (pytest-xdist), each worker keeps to a couple of threads for its numerical libraries
# (BLAS, OpenMP, Numba: UMAP and the layouts would otherwise each start one a processor thread, and the
# workers would fight over the cores). Set before the libraries are imported.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "2")


# Workers for `-n auto`: about one a physical core (half the logical processors), at most 8. More gain
# nothing: the layout tests run together on one worker (about 20 s with their set-up), and every worker
# first builds its own test library (about 4.5 s). Measured on an i5-14600K (20 logical processors):
# 4 workers 34 s, 8 28 s, 12 27 s, 16 and 20 32 s.
MAX_WORKERS = 8


def pytest_xdist_auto_num_workers(config):
    return max(1, min(MAX_WORKERS, (os.cpu_count() or 2) // 2))


# A test that runs longer than this is taken as hung: every thread's traceback is printed (where it
# hangs) and its process ends (with pytest-xdist the worker, reported as crashed; the others go on).
# The slowest tests take about 15 s (the 3D views, a walk planned whole), the library set-up 4.5 s.
TEST_TIMEOUT = float(os.environ.get("HZ441_TEST_TIMEOUT", 60))


def pytest_configure(config):
    # Where the tracebacks go: a copy of the error output as it is now, for pytest catches it while a test runs, and what
    # it has caught is lost with the process.
    global _errors
    _errors = os.fdopen(os.dup(2), "w")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    faulthandler.dump_traceback_later(TEST_TIMEOUT, exit=True, file=_errors)
    try:
        return (yield)
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture(autouse=True)
def _collected_here():
    """What a test leaves behind is collected in the main thread. Python collects in whichever thread happens to be busy, and
    a widget deleted in another thread leaves its timers with Qt, which then calls an object that is gone: some later test
    crashed, never the one to blame."""
    yield
    if "PySide6.QtWidgets" in sys.modules:
        gc.collect()


def pytest_unconfigure(config):
    shutil.rmtree(_CONFIG, ignore_errors=True)


# The test library (five synthetic songs, analysed, the space "all" fitted), built once per process: the
# test files share it (with pytest-xdist, once per worker). Imported here, after the settings above.

from hz441 import Project  # noqa: E402
from hz441.embedding import STANDARD_SPACES  # noqa: E402

from helpers import song_files  # noqa: E402


@pytest.fixture(scope="session")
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


@pytest.fixture
def stand_ins(monkeypatch):
    """Two sounds that make none, and do at once what they are told."""
    from PySide6.QtCore import QObject, Signal

    from hz441.gui import player

    class Sound(QObject):
        playingChanged = Signal(bool)
        durationChanged = Signal(float)
        ended = Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            self.what, self.playing, self.settled, self.position, self.volume = None, False, True, 0.0, None
            self.starting = False               # (set by a test: still loading, and then to play)

        active = property(lambda self: self.playing or self.starting)
        resume = property(lambda self: self.position)

        def _play(self, on):
            self.starting = False
            if on != self.playing:
                self.playing = on
                self.playingChanged.emit(on)

        def load(self, what, seconds, play, soon=False):
            self.what, self.position, self.soon = what, seconds, soon
            self.durationChanged.emit(100.0)
            self._play(play)

        def release(self):
            self.what = None
            self._play(False)
            self.durationChanged.emit(0.0)

        def play(self):
            self._play(True)

        def pause(self):
            self._play(False)

        def seek(self, seconds):
            self.position = seconds

        def set_volume(self, volume):
            self.volume = volume

        def shutdown(self):
            self.what = "shut down"

    monkeypatch.setattr(player, "FileSound", type("FileSound", (Sound,), {}))
    monkeypatch.setattr(player, "StreamSound", type("StreamSound", (Sound,), {}))


@pytest.fixture
def own(project, tmp_path):
    """The test library, copied with its music, so that a test can change it. (`own.lose` takes files away.)"""
    old = project.data_dir.parent
    for name in ("music", "data"):
        shutil.copytree(old / name, tmp_path / name)
    p = Project(tmp_path / "data")
    with p.library.db as db:
        for table, column in (("tracks", "path"), ("files", "path"), ("sources", "path"), ("choices", "folder")):
            db.execute(f"UPDATE {table} SET {column} = replace({column}, ?, ?)", (str(old.resolve()), str(tmp_path.resolve())))

    def lose(*names):
        """Songs by name. Returns their numbers."""
        lost = [t for t, track in p.tracks().items() if Path(track.path).stem in names]
        for t in lost:
            Path(p.tracks()[t].path).unlink()
        assert p.scan().lost == lost and len(lost) == len(names)
        return lost

    p.lose = lose
    yield p
    p.close()

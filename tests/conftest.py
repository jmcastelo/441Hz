"""Test session set-up: settings kept apart from the user's, and from other test processes.

What the tests make once and find again the next time is in `kept.py`.

The tests store their settings under the organisation `441hz-tests` and clear them freely. Pointing
`XDG_CONFIG_HOME` at a fresh temporary folder before Qt reads it gives every test process (each
pytest-xdist worker runs one) a settings store of its own, so parallel workers do not clear each
other's settings, and nothing is written under the user's ~/.config.
"""

import faulthandler
import gc
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pytest

import touched
import watch

for _old in Path(tempfile.gettempdir()).glob("441hz-tests-config-*"):      # left by runs that were cut short
    try:
        if time.time() - _old.stat().st_mtime > 24 * 3600:
            shutil.rmtree(_old, ignore_errors=True)
    except OSError:                                                         # (another process was faster)
        pass
_CONFIG = tempfile.mkdtemp(prefix="441hz-tests-config-")
os.environ["XDG_CONFIG_HOME"] = _CONFIG
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("HZ441_SILENT", "1")      # nothing is heard on the speakers (HZ441_SILENT= to listen)
os.environ.update(QT_MESSAGE_PATTERN=watch.PATTERN, QT_FORCE_STDERR_LOGGING="1")          # read by `watch.py`

# Run in parallel (pytest-xdist), each worker keeps to a couple of threads for its numerical libraries
# (BLAS, OpenMP, Numba: UMAP and the layouts would otherwise each start one a processor thread, and the
# workers would fight over the cores). Set before the libraries are imported.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "2")


# Workers for `-n auto`: about one for each real core, taken as 7 in 10 logical processors. Measured for the full run on an i5-14600K
# (14 cores, 20 logical processors): 10 workers 66 s, 14 58 s, 18 59 s.
MAX_WORKERS = 16


def pytest_xdist_auto_num_workers(config):
    return max(1, min(MAX_WORKERS, (os.cpu_count() or 2) * 7 // 10))


# A test that runs longer than this is taken as hung: every thread's traceback is printed (where it
# hangs) and its process ends (with pytest-xdist the worker, reported as crashed; the others go on).
# The slowest test takes 15 s alone, and up to 27 s in a full run.
TEST_TIMEOUT = float(os.environ.get("HZ441_TEST_TIMEOUT", 60))

RULE_PARTS = int(os.environ.get("HZ441_RULES") or 0)         # of a long run of the rules (`rules.py`)

LASTING = 20_000        # objects that outlive a test: mostly those of libraries that it was the first to load


def pytest_configure(config):
    # Where the tracebacks go: a copy of the error output as it is now, for pytest catches it while a test runs, and what
    # it has caught is lost with the process.
    global _errors
    _errors = os.fdopen(os.dup(2), "w")
    # The processes that analyse songs and read notes are split off from one that has these loaded, and need not load them each.
    multiprocessing.set_forkserver_preload(["hz441.features.batch", "hz441.features.part_notes", "librosa.beat", "librosa.feature",
                                            "scipy.signal", "soundfile"])
    if not RULE_PARTS:                          # (a run of its own kind: nothing is noted of it for the next one)
        touched.plug_in(config, _times)         # which lines of the program each test runs
    watch.plug_in(config)


# --- the longest tests first ----------------------------------------------------------------
# A long test that comes last keeps all the other workers waiting. What each took is noted at the end of a run for the next one, and
# told to the workers by the process that starts them, as they must all have the same order.

def _name(nodeid):
    return nodeid.split("@")[0]                 # (without the group that pytest-xdist adds)


def _took():
    try:
        return json.loads((kept.FOLDER / "took.json").read_text())
    except (OSError, ValueError):
        return {}


def pytest_configure_node(node):
    global _known
    if _known is None:
        _known = _took()
    node.workerinput["took"] = _known
    node.workerinput["lines"] = node.config.pluginmanager.hasplugin("441hz-keeper")


_known, _times = None, {}


def pytest_collection_modifyitems(config, items):
    took = getattr(config, "workerinput", {}).get("took")
    if took:
        items.sort(key=lambda item: -took.get(_name(item.nodeid), 1.0))


def pytest_generate_tests(metafunc):
    """A long run of the rules is cut into parts, which can go on at the same time."""
    if RULE_PARTS and metafunc.definition.get_closest_marker("rule"):
        metafunc.fixturenames.append("_part")
        metafunc.parametrize("_part", range(RULE_PARTS))


def pytest_runtest_logreport(report):
    _times[_name(report.nodeid)] = _times.get(_name(report.nodeid), 0.0) + report.duration


def pytest_sessionfinish(session):
    if _times and not hasattr(session.config, "workerinput") and not RULE_PARTS and not os.environ.get("HZ441_PLANTED"):
        kept.FOLDER.mkdir(parents=True, exist_ok=True)
        part = kept.FOLDER / f"took.{os.getpid()}"
        part.write_text(json.dumps(_took() | {name: round(seconds, 3) for name, seconds in _times.items()}))
        part.replace(kept.FOLDER / "took.json")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    faulthandler.dump_traceback_later(TEST_TIMEOUT, exit=True, file=_errors)
    try:
        return (yield)
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture(autouse=True)
def _collected_here():
    """What a test leaves behind is collected in the main thread, after it, and never during it. Python would collect in whichever
    thread happens to be busy, and a widget deleted in another thread leaves its timers with Qt, which then calls an object that is
    gone: some later test crashed, never the one to blame. The program does without as well (`gui/rubbish.py`)."""
    gc.disable()
    yield
    gc.collect()
    if len(gc.get_objects()) > LASTING:
        gc.freeze()                             # what is left stays: it need not be looked through again after every test


@pytest.fixture(autouse=True)
def _reads_no_notes_unasked(request, monkeypatch):
    """A window reads the notes of parts that lack them as soon as it opens, in processes of its own. Only a test that is about it
    (`@pytest.mark.reads_notes`) has to wait for that."""
    if "hz441.gui.song_work" in sys.modules and not request.node.get_closest_marker("reads_notes"):
        monkeypatch.setattr(sys.modules["hz441.gui.song_work"].SongWork, "read_parts", lambda self: None)


@pytest.fixture
def gone_wrong(pytestconfig):
    """The errors in handlers and jobs so far (`watch.py`), for a test that causes them. It clears them, or fails."""
    return pytestconfig.pluginmanager.getplugin("441hz-watcher").errors


def pytest_unconfigure(config):
    shutil.rmtree(_CONFIG, ignore_errors=True)


# The test library (five synthetic songs, analysed, the space "all" fitted): made once for each state of the program (`kept.py`),
# and copied for each process, whose test files share it. Imported here, after the settings above.

from hz441 import Project  # noqa: E402
from hz441.embedding import STANDARD_SPACES  # noqa: E402

import kept  # noqa: E402
from helpers import song_files  # noqa: E402


def make_library(root):
    music = root / "music"
    music.mkdir(parents=True)
    n = song_files(music)

    p = Project(root / "data")
    p.add_source(music)
    result = p.scan()
    assert result.added == n
    ok, err = p.extract(workers=2)
    assert (ok, err) == (n, 0)
    p.fit("all", STANDARD_SPACES["all"], n_components=8, n_states=6, per_track=100)
    p.close()


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("lib")
    kept.library(root, make_library)
    return Project(root / "data")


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
    kept.moved(tmp_path, old)
    p = Project(tmp_path / "data")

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

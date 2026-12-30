"""What fails a test beside its own assertions (`watch.py`), and that nothing of ours has the name of a method of Qt."""

import ast
import importlib
import inspect
import json
import os
import pkgutil
import subprocess
import sys
import textwrap
import tomllib
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest

import watch

TESTS = """\
import sys, threading, time
import pytest
from PySide6.QtCore import QCoreApplication, QObject, QThread, QTimer, Signal, qWarning
from hz441.panel import Panel

@pytest.fixture(scope="module", autouse=True)
def app():
    yield QCoreApplication.instance() or QCoreApplication([])

@pytest.fixture
def panel():
    return Panel()

@pytest.fixture
def broken_in_setup(panel):
    panel.pressed.emit(0)

@pytest.fixture
def broken_in_teardown(panel):
    yield
    panel.pressed.emit(0)

def let(app, until):
    end = time.monotonic() + 5
    while not until() and time.monotonic() < end:
        app.processEvents()

def test_well(panel):
    sys.here = QThread.currentThread()      # (this one always runs)
    panel.pressed.emit(1)

def test_slot(panel):
    panel.pressed.emit(0)

def test_slot_after(panel):                 # the one before does not count here
    panel.pressed.emit(1)

def test_timer(app, panel):
    panel.wait(0)
    let(app, lambda: panel.waited)

def test_many_times(panel):
    for _ in range(30):
        panel.pressed.emit(0)

def test_own_mistake_too(panel):
    panel.pressed.emit(0)
    assert "this" == "that"

def test_setup(broken_in_setup):
    pass

def test_teardown(broken_in_teardown):
    pass

def test_meant(panel, gone_wrong):
    panel.pressed.emit(0)
    assert [str(exc) for exc in gone_wrong] == ["division by zero"]
    gone_wrong.clear()

def test_meant_and_not_cleared(panel, gone_wrong):
    panel.pressed.emit(0)

def test_in_a_thread():
    thread = threading.Thread(target=lambda: 1 / 0)
    thread.start()
    thread.join()

def test_as_it_is_deleted():
    class Bad:
        def __del__(self):
            1 / 0
    Bad()

def test_timer_left(panel):
    panel.wait(50_000)

def test_timer_left_in_what_stays():
    sys.stays = Panel()
    sys.stays.wait(50_000)

def test_after_it():
    assert not sys.stays.timer.isActive()

def test_thread_of_qt_left():
    sys.sound = QThread(objectName="sound")
    sys.sound.start()

def test_after_that_thread():
    assert sys.sound.wait(3000)

def test_timer_stopped(panel):
    panel.wait(50_000)
    panel.timer.stop()

def test_timer_of_a_library():
    library = QObject()
    library.timer = QTimer(library)
    library.timer.start(50_000)
    sys.kept = library

def test_thread_left():
    threading.Thread(target=Panel.rest, args=(4,), name="slow one", daemon=True).start()

def test_thread_about_to_end():
    threading.Thread(target=time.sleep, args=(0.1,)).start()

def test_qt_warns():
    qWarning("QObject::killTimer: Timers cannot be stopped from another thread")

def test_qt_says_what_does_not_matter():
    qWarning("This plugin does not support raise()")

@pytest.mark.qt_warns("cannot be stopped")
def test_qt_warns_as_meant():
    qWarning("QObject::killTimer: Timers cannot be stopped from another thread")

@pytest.mark.qt_warns("cannot be stopped")
def test_qt_warns_of_something_else():
    qWarning("QPainter::begin: Paint device returned engine == 0")
"""
PANEL = """\
import time

from PySide6.QtCore import QObject, QTimer, Signal


class Panel(QObject):
    pressed = Signal(int)

    def __init__(self):
        super().__init__()
        self.waited = False
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self.late)
        self.pressed.connect(self.divide)

    def divide(self, by):
        return 1 / by

    def wait(self, ms):
        self.timer.start(ms)

    def late(self):
        self.waited = True
        self.divide(0)

    def rest(seconds):
        time.sleep(seconds)
"""
CONFTEST = """\
import json, os
import pytest
import watch
os.environ.update(QT_MESSAGE_PATTERN=watch.PATTERN, QT_FORCE_STDERR_LOGGING="1")
watch.PATIENCE = 0.6
said = {}
def pytest_configure(config): watch.plug_in(config)
@pytest.fixture
def gone_wrong(pytestconfig): return pytestconfig.pluginmanager.getplugin("441hz-watcher").errors
def pytest_runtest_logreport(report):
    if report.failed: said.setdefault(report.nodeid.split("::")[1], []).append([report.when, str(report.longrepr)])
def pytest_unconfigure(config):
    with open("said.json", "w") as f: json.dump(said, f)
"""


@pytest.fixture(scope="module")
def said(tmp_path_factory):
    """{test: [(phase, what its failure says)]} of a small project whose tests go wrong in every way."""
    root = tmp_path_factory.mktemp("watched")
    asked = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]
    filters = f"filterwarnings = {json.dumps(asked['filterwarnings'])}"
    for file, text in (("src/hz441/__init__.py", ""), ("src/hz441/panel.py", PANEL), ("tests/test_small.py", TESTS),
                       ("tests/conftest.py", CONFTEST), ("tests/watch.py", Path(watch.__file__).read_text()),
                       ("pyproject.toml", "[tool.pytest.ini_options]\n" + filters)):
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text(text)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")} | {"PYTHONPATH": str(root / "src")}
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=root, env=env,
                         capture_output=True, text=True, timeout=40)
    assert (root / "said.json").exists(), out.stdout + out.stderr
    return json.loads((root / "said.json").read_text())


class TestWhatFails:
    """Each case is a test of the small project."""

    @pytest.mark.parametrize("name", ["test_well", "test_slot_after", "test_meant", "test_timer_stopped", "test_timer_of_a_library",
                                      "test_thread_about_to_end", "test_after_it", "test_after_that_thread",
                                      "test_qt_says_what_does_not_matter", "test_qt_warns_as_meant"])
    def test_nothing(self, said, name):
        assert name not in said

    @pytest.mark.parametrize("name, phase, first", [
        ("test_slot", "call", "In a handler or a job: ZeroDivisionError: division by zero (panel.py:17, divide)"),
        ("test_timer", "call", "In a handler or a job: ZeroDivisionError: division by zero (panel.py:17, divide)"),
        ("test_many_times", "call", "In a handler or a job, 30 times: ZeroDivisionError: division by zero (panel.py:17, divide)"),
        ("test_meant_and_not_cleared", "call", "In a handler or a job: ZeroDivisionError: division by zero (panel.py:17, divide)"),
        ("test_setup", "setup", "In a handler or a job: ZeroDivisionError: division by zero (panel.py:17, divide)"),
        ("test_teardown", "teardown", "In a handler or a job: ZeroDivisionError: division by zero (panel.py:17, divide)"),
        ("test_timer_left", "teardown", "Still running after the test: timer timer of Panel"),
        ("test_timer_left_in_what_stays", "teardown", "Still running after the test: timer timer of Panel"),
        ("test_thread_of_qt_left", "teardown", "Still running after the test: thread sound"),
        ("test_qt_warns", "call", "Qt warns: QObject::killTimer: Timers cannot be stopped from another thread"),
        ("test_qt_warns_of_something_else", "call", "Qt warns: QPainter::begin: Paint device returned engine == 0")])
    def test_and_what_it_says(self, said, name, phase, first):
        (when, text), = said[name]
        assert (when, text.splitlines()[0]) == (phase, first)

    def test_a_thread_that_goes_on(self, said):
        (when, text), = said["test_thread_left"]
        assert (when, text) == ("teardown", "Still running after the test: thread slow one (panel.py:27, rest)")

    @pytest.mark.parametrize("name", ["test_in_a_thread", "test_as_it_is_deleted"])
    def test_what_pytest_finds(self, said, name):
        assert "ZeroDivisionError" in said[name][0][1]

    def test_a_failure_of_its_own_comes_first(self, said):
        (when, text), = said["test_own_mistake_too"]
        assert when == "call" and text.index("'this' == 'that'") < text.index("In a handler or a job: ZeroDivisionError")


def test_where_it_is_said_to_be():
    """The last place in the program; of what never came there, the last of all."""
    def steps(*files):
        return [traceback.FrameSummary(file, n + 1, "f") for n, file in enumerate(files)]

    assert watch.place(steps("/x/tests/a.py", "/x/src/hz441/b.py", "/x/src/hz441/c.py", "/lib/d.py")) == "c.py:3, f"
    assert watch.place(steps("/x/tests/a.py", "/lib/d.py")) == "d.py:2, f"
    assert watch.place([]) == "?"


class TestTheClock:
    def after(self, processes, *took):
        """What it says of tests that took so long, each (name, seconds, marked)."""
        clock, said = watch.Clock(processes), []
        for name, seconds, marked in took:
            for when, duration in (("setup", 9.0), ("call", seconds)):
                clock.pytest_runtest_logreport(SimpleNamespace(when=when, duration=duration, nodeid=name, keywords={"slow": 1} if marked else {}))
        clock.pytest_terminal_summary(SimpleNamespace(section=said.append, line=said.append))
        return said[1:]

    def test_only_the_slow_that_do_not_say_why(self):
        assert self.after(0, ("a", 1.6, False), ("b", 5.0, True), ("c", 1.4, False), ("d@group", 3.0, False)) == ["3.0 s  d", "1.6 s  a"]

    def test_more_patient_among_many(self):
        assert self.after(6, ("a", 2.0, False)) == ["2.0 s  a"] and self.after(7, ("a", 2.0, False)) == []
        assert self.after(14, ("a", 3.8, False)) == ["3.8 s  a"]


# --- names of Qt -----------------------------------------------------------------------------------

# Methods of ours that Qt or pyqtgraph is to call in place of its own. Another one that has the name of theirs is a mistake, or is named here.
MEANT = set("""
    addItem boundingRect bytesAvailable changeEvent closeEvent columnCount contextMenuEvent count data done event eventFilter expandingDirections filterAcceptsRow flags
    hasChildren hasHeightForWidth headerData heightForWidth hideEvent hidePopup index initStyleOption isSequential itemAt keyPressEvent leaveEvent
    linkedViewChanged minimumSize minimumSizeHint mouseDoubleClickEvent mouseDragEvent mouseMoveEvent mousePressEvent mouseReleaseEvent
    moveEvent paint paintEvent parent polish readData resizeEvent rowCount setGeometry showEvent showPopup sizeFromContents sizeHint
    styleHint takeAt tickStrings tickValues viewRangeChanged viewportEvent wheelEvent writeData
""".split())


def hidden(cls) -> set[str]:
    """Names that are given to something in this class, though a class of Qt or of a library above it has a method of that name."""
    theirs = [base for base in cls.__mro__ if not base.__module__.startswith("hz441") and base is not object]
    body, = ast.parse(textwrap.dedent(inspect.getsource(cls))).body
    names = {node.attr for node in ast.walk(body) if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
             and isinstance(node.value, ast.Name) and node.value.id == "self"}
    for node in body.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names |= {node.name} - MEANT
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            names |= {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return {name for name in names if not name.startswith("__") and any(callable(vars(base).get(name)) for base in theirs)}


def test_nothing_hides_a_method_of_qt():
    """Qt and pyqtgraph call the methods of a widget or a chart item by their names, pyqtgraph `shape()` at each click: an attribute of ours
    with such a name was called in its place."""
    from shiboken6 import Shiboken

    import hz441.gui

    modules = [importlib.import_module(f"hz441.gui.{m.name}") for m in pkgutil.iter_modules(hz441.gui.__path__)]
    classes = {cls for module in modules for _, cls in inspect.getmembers(module, inspect.isclass)
               if cls.__module__.startswith("hz441") and issubclass(cls, Shiboken.Object)}
    assert len(classes) > 150
    assert {cls.__name__: names for cls in classes if (names := hidden(cls))} == {}


def test_what_hides_one():
    from PySide6.QtWidgets import QWidget

    class Panel(QWidget):
        pos = 3
        size: int = 4
        other = 5

        def __init__(self):
            super().__init__()
            self.window, self.mine = 1, 2
            self.child = QWidget()
            self.child.width = 7                # (of another)

        def paintEvent(self, event):
            pass

        def render(self):
            pass

        @property
        def height(self):
            pass

    assert hidden(Panel) == {"pos", "size", "window", "render", "height"}

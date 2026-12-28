"""What goes wrong while a test runs without stopping it, and what it leaves running. Either makes the test fail.

- An error in what a button, a signal or a timer calls (a handler), or in a job. Qt goes on after it, and Python only prints it.
- What Qt itself complains of: a timer stopped from another thread, a file that cannot be drawn into.
- A thread, or a timer of the program, that still runs when the test and its fixtures have ended.

Errors in other threads, and in objects as they are deleted, are pytest's own to find (`filterwarnings` in `pyproject.toml`).

A test that takes longer than a second is marked `@pytest.mark.slow("why")`. One that is not is named at the end of the run, and passes:
how long it takes depends on the computer, and on what else it does.

A test that means something to go wrong takes the fixture `gone_wrong`, a list: it looks at what is there, and clears it.
"""

import gc
import os
import re
import sys
import threading
import time
import traceback
from collections import Counter

import pytest

QT_SAYS = "Qt warns: "          # put before its warnings, which could not be told from other output otherwise
PATTERN = "%{if-warning}" + QT_SAYS + "%{endif}%{if-critical}" + QT_SAYS + "%{endif}%{message}"
HARMLESS = ("This plugin does not support",                 # (said of windows that are shown nowhere)
            "Could not open media. FFmpeg error description: Immediate exit requested")    # (another song was asked for meanwhile)
OF_LIBRARIES = {"PollThread", "TMonitor", "_DummyThread"}       # (wgpu's and tqdm's, one for the whole process; threads of Qt)
PATIENCE = 2.0                  # seconds: what is about to end may do so
OURS = "hz441"
SLOW = 1.5                      # seconds: a test that takes longer is to say why (more than the second it is said to have, not to waver),
CROWDED = 2.5                   # times as long when many processes share the computer,
MANY = 6                        # as more than these do


def place(steps: traceback.StackSummary) -> str:
    """The last of these steps that is in the program, or else the last."""
    ours = [s for s in steps if f"{os.sep}{OURS}{os.sep}" in s.filename] or steps
    return f"{os.path.basename(ours[-1].filename)}:{ours[-1].lineno}, {ours[-1].name}" if ours else "?"


def told(exc: BaseException) -> str:
    """An error in one line, with its place, and below it how it came to that."""
    return f"{type(exc).__name__}: {exc} ({place(traceback.extract_tb(exc.__traceback__))})\n" + "".join(traceback.format_exception(exc))


def warnings_of_qt(text: str) -> list[str]:
    return [line for line in re.findall(f"^{QT_SAYS}(.*)$", text, re.M) if not line.startswith(HARMLESS)]


def threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if type(t).__name__ not in OF_LIBRARIES}


def doing(thread: threading.Thread) -> str:
    return f"{thread.name} ({place(traceback.extract_stack(sys._current_frames().get(thread.ident)))})"


def of_qt() -> list[str]:
    """The timers of the program that run, each with the widgets it is in, and Qt's threads. They are ended: the next test is not to blame."""
    if "PySide6.QtCore" not in sys.modules:
        return []
    from PySide6.QtCore import QThread, QTimer
    from shiboken6 import isValid

    out = []
    for o in [o for o in gc.get_objects() if issubclass(type(o), (QTimer, QThread))]:      # (the type: some objects answer for another one)
        if not isValid(o):
            continue
        if isinstance(o, QThread):
            if o.isRunning() and o != QThread.currentThread():
                out.append(f"thread {o.objectName() or type(o).__name__}")
                o.quit()
        elif o.isActive():
            within, parent = [], o.parent()
            while parent is not None:
                within.append(parent)
                parent = parent.parent()
            if any(type(w).__module__.startswith(OURS) for w in within):
                name = next((n for n, value in vars(within[0]).items() if value is o), "a timer")
                out.append(f"timer {name} of {' in '.join(type(w).__name__ for w in within[:4])}")
                o.stop()
    return sorted(out)


class Watcher:
    def __init__(self):
        self.errors: list[BaseException] = []
        self.before: set[threading.Thread] = set()
        self.expected: set[str] = set()

    # --- pytest's side ---

    def pytest_configure(self, config):
        self._hook, sys.excepthook = sys.excepthook, self._error

    def pytest_unconfigure(self, config):
        sys.excepthook = self._hook

    def _error(self, _kind, exc, _trace):
        self.errors.append(exc)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item):
        self.before = threads()
        self.expected = {mark.args[0] for mark in item.iter_markers("qt_warns")}
        return (yield from self._watched(item, "setup"))

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item):
        return (yield from self._watched(item, "call"))

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self, item):
        return (yield from self._watched(item, "teardown"))

    def _watched(self, item, phase):
        """One phase of a test. An error of its own goes before what is found here, which is then added to it."""
        try:
            result = yield
        except BaseException as exc:
            for what in self.found(item, phase):
                exc.add_note(what)
            raise
        found = self.found(item, phase)
        if found:
            pytest.fail("\n\n".join(found), pytrace=False)
        return result

    # --- what is found ---

    def found(self, item, phase: str) -> list[str]:
        errors = Counter(told(exc) for exc in self.errors)                      # (a timer makes the same one many times)
        out = [f"In a handler or a job{f', {n} times' if n > 1 else ''}: {what}" for what, n in errors.items()]
        self.errors.clear()
        said = "\n".join(text for when, kind, text in item._report_sections if (when, kind) == (phase, "stderr"))
        out += [f"Qt warns: {line}" for line in warnings_of_qt(said) if not any(re.search(p, line) for p in self.expected)]
        if phase == "teardown":
            out += [f"Still running after the test: {what}" for what in self.left()]
        return out

    def left(self) -> list[str]:
        """The threads and timers that go on. (`before`: the threads there were when the test began.)"""
        until = time.monotonic() + PATIENCE
        while (on := threads() - self.before) and time.monotonic() < until:
            time.sleep(0.005)
        return [f"thread {doing(t)}" for t in on] + of_qt()


class Clock:
    """Names the tests that take long and do not say why."""

    def __init__(self, processes: int):
        self.limit = SLOW * (CROWDED if processes > MANY else 1)
        self.slow: dict[str, float] = {}

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.duration > self.limit and "slow" not in report.keywords and not os.environ.get("HZ441_RULES"):
            self.slow[report.nodeid.split("@")[0]] = report.duration

    def pytest_terminal_summary(self, terminalreporter):
        if self.slow:
            terminalreporter.section('slow, and not marked @pytest.mark.slow("why")')
            for test, seconds in sorted(self.slow.items(), key=lambda x: -x[1]):
                terminalreporter.line(f"{seconds:.1f} s  {test}")


def plug_in(config) -> None:
    """Called by `conftest.py`."""
    config.pluginmanager.register(Watcher(), "441hz-watcher")
    if not hasattr(config, "workerinput"):              # (one process hears of all the tests)
        config.pluginmanager.register(Clock(len(getattr(config.option, "tx", None) or [])), "441hz-clock")

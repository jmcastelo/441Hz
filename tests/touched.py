"""Which lines of the program each test runs.

`Recorder` notes them while the tests run. Python reports each line of a function the first time it runs in a test, and is then told to
keep quiet about it, which costs nothing that can be measured (`sys.monitoring`). It does not see what runs in other processes, nor
code that Numba has compiled.

`Lines` keeps what was noted, beside the text of the program it was noted for. When the program changes, the numbers are carried over
to the lines as they are now. It is written by each full run, and by each run of `changed.py` for the tests in it.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = "src/hz441/"
FOLDER = ROOT / ".pytest_cache" / "441hz"
RECORD = "HZ441_LINES"          # set by `changed.py`: note the lines although it is not a full run
_TOOL = 4                       # of the numbers that `sys.monitoring` leaves free


def texts(root: Path = ROOT) -> dict[str, str]:
    """{file: its text} of the program and the tests, as they are now."""
    return {str(p.relative_to(root)): p.read_text() for folder in ("src", "tests") for p in sorted((root / folder).rglob("*.py"))}


def write(path: Path, what) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}")
    part.write_text(json.dumps(what))
    part.replace(path)


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def base(test: str) -> str:
    """A test's name without its parameters."""
    return test.split("[")[0]


# --- while the tests run ----------------------------------------------------------------------

class Recorder:
    """A plugin of pytest. `ran` is {test: {file: lines}}. What a fixture that is shared by several tests runs counts for each of them."""

    def __init__(self, root: Path = ROOT):
        self.start = f"{root / PROGRAM}/"
        self.ran: dict[str, dict[str, list[int]]] = {}
        self._now: list[set] = [set()]                  # of the test, and of the shared fixtures being made in it
        self._shared: dict[int, set] = {}

    def _line(self, code, line):
        if code.co_filename.startswith(self.start) and code.co_name != "<module>":
            self._now[-1].add((code.co_filename, line))
        return sys.monitoring.DISABLE

    def pytest_configure(self, config):
        m = sys.monitoring
        m.use_tool_id(_TOOL, "441hz tests")
        m.register_callback(_TOOL, m.events.LINE, self._line)
        m.set_events(_TOOL, m.events.LINE)

    def pytest_unconfigure(self, config):
        sys.monitoring.free_tool_id(_TOOL)

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if fixturedef.scope == "function":
            return (yield)
        self._now.append(set())
        sys.monitoring.restart_events()
        try:
            return (yield)
        finally:
            self._shared.setdefault(id(fixturedef), set()).update(self._now.pop())
            sys.monitoring.restart_events()

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        self._now.append(set())
        sys.monitoring.restart_events()
        try:
            return (yield)
        finally:
            got = self._now.pop()
            for definitions in item._fixtureinfo.name2fixturedefs.values():
                for d in definitions:
                    got |= self._shared.get(id(d), set())
            lines: dict[str, list[int]] = {}
            for file, line in sorted(got):
                lines.setdefault(PROGRAM + file[len(self.start):], []).append(line)
            self.ran[item.nodeid.split("@")[0]] = lines

    def pytest_sessionfinish(self, session):
        if hasattr(session.config, "workeroutput"):
            session.config.workeroutput["lines"] = self.ran


class Keeper:
    """The other plugin, in the process that reports: gathers what the workers noted, and writes it when the run ends.
    `everything`: a run of all the tests, which also says how they stand (`Standing`)."""

    def __init__(self, everything: bool, seconds: dict[str, float], recorder: Recorder | None, folder: Path = FOLDER):
        self.everything, self.seconds, self.recorder, self.folder = everything, seconds, recorder, folder
        self.texts = texts()                            # as the program was when the run began
        self.ran: dict[str, dict[str, list[int]]] = {}
        self.failed: list[str] = []

    def pytest_testnodedown(self, node, error):
        self.ran |= (getattr(node, "workeroutput", None) or {}).get("lines", {})

    def pytest_runtest_logreport(self, report):
        test = report.nodeid.split("@")[0]
        if report.failed and test not in self.failed:
            self.failed.append(test)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        if self.recorder:
            self.ran |= self.recorder.ran
        whole = exitstatus in (0, 1) and not session.shouldfail and not session.shouldstop          # not cut short
        done = self.everything and whole and set(self.seconds) <= set(self.ran)                     # and no worker lost
        if self.ran:
            Lines.load(self.folder).brought_to(self.texts).with_run(self.ran, self.seconds, done).save(self.folder)
        write(self.folder / "last.json", {"ran": list(self.ran), "failed": self.failed})
        if self.everything:
            Standing.load(self.folder).after(self.ran, self.failed, self.texts, done, everything=done).save(self.folder)


def is_everything(config) -> bool:
    """Whether a run was asked for all the tests."""
    option = config.option
    return ([Path(a).resolve() for a in config.args] == [ROOT / "tests"] and not (option.keyword or option.markexpr or option.deselect)
            and not any(getattr(option, name, None) for name in ("lf", "stepwise", "collectonly", "ignore", "ignore_glob")))


def plug_in(config, seconds: dict[str, float]) -> None:
    """Called by `conftest.py`. `seconds` is filled by it as the tests end."""
    if hasattr(config, "workerinput"):
        if config.workerinput.get("lines"):
            config.pluginmanager.register(Recorder(), "441hz-recorder")
        return
    everything = is_everything(config)
    if everything or os.environ.get(RECORD):
        alone = not getattr(config.option, "numprocesses", None)
        recorder = Recorder() if alone else None
        if recorder:
            config.pluginmanager.register(recorder, "441hz-recorder")
        config.pluginmanager.register(Keeper(everything, seconds, recorder), "441hz-keeper")


# --- what was noted -----------------------------------------------------------------------------

def carried(old: str, new: str) -> dict[int, range]:
    """{line of the old text: the lines of the new one that it has become}, without those that are gone."""
    a, b = old.split("\n"), new.split("\n")
    out = {}
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal" or tag == "replace" and i2 - i1 == j2 - j1:
            out |= {i + 1: range(i - i1 + j1 + 1, i - i1 + j1 + 2) for i in range(i1, i2)}
        elif tag == "replace":
            out |= {i + 1: range(j1 + 1, j2 + 1) for i in range(i1, i2)}
    return out


@dataclass
class Lines:
    texts: dict[str, str] = field(default_factory=dict)                 # what the numbers of the lines are for
    seconds: dict[str, float] = field(default_factory=dict)             # {test: how long it took}
    lines: dict[str, dict[str, list[int]]] = field(default_factory=dict)        # {file: {test: the lines it ran}}

    @classmethod
    def load(cls, folder: Path = FOLDER) -> Lines:
        return cls(**read(folder / "touched.json"))

    def save(self, folder: Path = FOLDER) -> None:
        write(folder / "touched.json", {"texts": self.texts, "seconds": self.seconds, "lines": self.lines})

    def brought_to(self, texts: dict[str, str]) -> Lines:
        """The same for the program as it is in `texts`."""
        lines = {}
        for file, tests in self.lines.items():
            if file not in texts:
                continue
            if texts[file] != self.texts[file]:
                now = carried(self.texts[file], texts[file])
                tests = {t: sorted({n for i in ran for n in now.get(i, ())}) for t, ran in tests.items()}
            lines[file] = tests
        return Lines(texts, self.seconds, lines)

    def with_run(self, ran: dict[str, dict[str, list[int]]], seconds: dict[str, float], everything: bool) -> Lines:
        """With what these tests ran, in place of what they had run before; `everything`: there are no others any more."""
        lines = {} if everything else {f: {t: v for t, v in tests.items() if t not in ran} for f, tests in self.lines.items()}
        for test, files in ran.items():
            for file, numbers in files.items():
                lines.setdefault(file, {})[test] = numbers
        kept = {} if everything else {t: s for t, s in self.seconds.items() if t not in ran}
        return Lines(self.texts, kept | {t: seconds.get(t, 0.0) for t in ran}, lines)

    def tests_of(self, file: str, numbers: Iterable[int]) -> set[str]:
        """The tests that run one of these lines."""
        numbers = set(numbers)
        return {t for t, ran in self.lines.get(file, {}).items() if not numbers.isdisjoint(ran)}

    def __post_init__(self):
        self._sizes = None

    def weight(self, test: str) -> float:
        """How far a test is from the point: it runs much of the program, or takes long."""
        if self._sizes is None:
            self._sizes = {}
            for tests in self.lines.values():
                for t, ran in tests.items():
                    self._sizes[t] = self._sizes.get(t, 0) + len(ran)
        return self._sizes.get(test, 0) * (0.1 + self.seconds.get(test, 1.0))


@dataclass
class Standing:
    """How the tests stand: the texts for which all that was asked passed the last time, and the tests that failed since."""

    texts: dict[str, str] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, folder: Path = FOLDER) -> Standing:
        return cls(**read(folder / "standing.json"))

    def save(self, folder: Path = FOLDER) -> None:
        write(folder / "standing.json", self.__dict__)

    def after(self, ran: Iterable[str], failed: Iterable[str], texts: dict[str, str], done: bool, everything: bool = False) -> Standing:
        """After a run. `done`: it was not cut short, and was all that was asked for; `everything`: it was every test there is, so that one
        that failed before and did not run is gone."""
        ran, failed = {t for name in ran for t in (name, base(name))}, list(failed)
        still = [t for t in self.failed if t not in ran and not everything] + failed
        return Standing(texts if done and not still else self.texts, still)

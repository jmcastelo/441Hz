"""Do the tests notice a mistake? `.venv/bin/python tests/plant.py`

Plants small mistakes in the program, one at a time and only in the memory, and runs the tests that run that line until one fails, the
most to the point first. A line whose mistakes no test notices is guarded by nothing.

    plant.py                                    in the lines changed since the last commit
    plant.py src/hz441/walk.py                  in a file
    plant.py src/hz441/walk.py::Walk.stop       in a function or class
    plant.py --no-numbers src/hz441/gui/river.py    without mistakes in numbers, of which painting has many that are a matter of taste
    plant.py --by-hand my_mistakes.py           those of a list MISTAKES = [(file, old text, new text), ...]

Of the places where a mistake can be made it takes `-n` at random; another `--seed` takes others.

The libraries are loaded once, by the process that starts. For each mistake it splits off a copy of itself, which imports the program
with the mistake in it. What the tests would fail at anyway proves nothing: in the end, those that noticed something are run once
without a mistake. Nor does a test that was stopped by its time limit. Work in other processes goes on without the mistake.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from collections.abc import Callable, Container, Iterable
from dataclasses import dataclass
from pathlib import Path

import choose
import mistakes
from changed import committed
from mistakes import Mistake
from touched import PROGRAM, ROOT, Lines, base, texts

# Seconds of tests for each mistake, by what they took the last time. Of 88 random mistakes that some test notices, the first 20 tests
# notice 86, in 6.6 s.
ENOUGH = 8.0
LIMIT = 40.0            # seconds after which a copy is stopped
AT_ONCE = max(1, (os.cpu_count() or 2) * 7 // 10)
QUIET = {"QT_QPA_PLATFORM": "offscreen", "HZ441_SILENT": "1", "HZ441_PLANTED": "1", "HZ441_TEST_TIMEOUT": "30", "OMP_NUM_THREADS": "1",
         "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}


# --- one try, in a process of its own ---------------------------------------------------------------

@dataclass
class Try:
    what: str               # "noticed", "not noticed", "stopped", "ended", "no test"
    by: str = ""            # the test that noticed
    said: str = ""
    tests: int = 0          # how many were run
    seconds: float = 0.0


class _Import:
    """Finds one module of the program, and gives it another text."""

    def __init__(self, path: Path, text: str):
        parts = path.relative_to(ROOT / "src").with_suffix("").parts
        self.package = parts[-1] == "__init__"
        self.name, self.path, self.text = ".".join(parts[:-1] if self.package else parts), path, text

    def find_spec(self, name, _path=None, _target=None):
        from importlib.machinery import SourceFileLoader
        from importlib.util import spec_from_file_location
        if name != self.name:
            return None
        text = self.text

        class Loader(SourceFileLoader):
            def get_code(self, _name):
                return compile(text, self.path, "exec", dont_inherit=True)

        return spec_from_file_location(name, self.path, loader=Loader(name, str(self.path)),
                                       submodule_search_locations=[str(self.path.parent)] if self.package else None)


class _Result:
    """Plugin of pytest: which tests failed first, and how many were run."""

    def __init__(self):
        self.ran, self.failed = 0, []

    def pytest_runtest_logreport(self, report):
        self.ran += report.when == "call"
        if report.failed:
            said = getattr(getattr(report.longrepr, "reprcrash", None), "message", "") or str(report.longrepr)
            self.failed.append([report.nodeid, said.splitlines()[0][:150] if said else ""])

    def pytest_collectreport(self, report):
        if report.failed:
            self.failed.append([report.nodeid, str(report.longrepr).strip().splitlines()[-1][:150]])


def _child(mistake: Mistake | None, tests: list[str], folder: Path, first_only: bool) -> None:
    import pytest
    out = os.open(folder / "said.txt", os.O_WRONLY | os.O_CREAT)
    os.dup2(out, 1)
    os.dup2(out, 2)
    tempfile.tempdir = str(folder)
    if mistake:
        sys.meta_path.insert(0, _Import(ROOT / mistake.file, mistake.planted))
        if "njit" in mistake.text:                          # machine code on the disk knows nothing of the mistake
            import numba
            numba.config.CACHE_DIR = str(folder / "numba")
    result = _Result()
    code = pytest.main([*tests, *(["-x"] if first_only else []), "-q", "-n", "0", "-p", "no:cacheprovider", "--basetemp", str(folder / "tmp"),
                        "--rootdir", str(ROOT)], plugins=[result])
    (folder / "result.json").write_text(json.dumps({"code": int(code), "ran": result.ran, "failed": result.failed}))


def judged(result: dict | None, status: int, stopped: bool, seconds: float, said: str = "") -> Try:
    """What became of a try. `result` is what the copy wrote (None: it did not get that far), `status` how it ended."""
    if result and result["failed"]:
        by, why = result["failed"][0]
        return Try("noticed", by, why, result["ran"], seconds)
    if stopped or "Timeout (" in said:                      # (by us, or by the limit of each test in `conftest.py`)
        return Try("stopped", seconds=seconds)
    if result and result["code"] == 0:
        return Try("not noticed", tests=result["ran"], seconds=seconds)
    last = (said.strip().splitlines() or [""])[-1][:150]
    return Try("ended", "", f"signal {-status}" if status < 0 else last, result["ran"] if result else 0, seconds)


def run_all(jobs: list[tuple[Mistake | None, list[str]]], tell: Callable[[int, Try], None], at_once: int = AT_ONCE,
            limit: float = LIMIT, first_only: bool = True, child: Callable = _child) -> list[Try]:
    """Each job in a copy of this process. `tell(number, try)` as they end."""
    out: list[Try] = [Try("no test") for _ in jobs]
    waiting, running = deque(i for i, (_, tests) in enumerate(jobs) if tests), {}
    with tempfile.TemporaryDirectory(prefix="441hz-plant-", ignore_cleanup_errors=True) as temporary:
        try:
            while waiting or running:
                while waiting and len(running) < at_once:
                    i = waiting.popleft()
                    folder = Path(temporary) / str(i)
                    folder.mkdir()
                    sys.stdout.flush()
                    sys.stderr.flush()
                    pid = os.fork()
                    if not pid:
                        _split_off(child, (*jobs[i], folder, first_only))
                    running[pid] = i, folder, time.monotonic()
                time.sleep(0.01)
                for pid, (i, folder, began) in list(running.items()):
                    seconds = time.monotonic() - began
                    stopped = seconds > limit
                    if stopped:
                        _stop(pid)
                    done, status = os.waitpid(pid, 0 if stopped else os.WNOHANG)
                    if done:
                        del running[pid]
                        _stop(pid)                          # what it may have started itself
                        out[i] = judged(_read(folder / "result.json"), os.waitstatus_to_exitcode(status), stopped, seconds,
                                        (folder / "said.txt").read_text(errors="replace") if (folder / "said.txt").exists() else "")
                        shutil.rmtree(folder, ignore_errors=True)
                        tell(i, out[i])
        finally:
            for pid in running:
                _stop(pid)
                os.waitpid(pid, 0)
    return out


def _split_off(child, arguments) -> None:
    status = 70
    try:
        os.setpgid(0, 0)
        child(*arguments)
        status = 0
    except BaseException as e:
        print(f"{type(e).__name__}: {e}", flush=True)
    finally:
        with contextlib.suppress(Exception):
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(status)


def _stop(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, signal.SIGKILL)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# --- what to try ----------------------------------------------------------------------------------------

def load() -> None:
    """The libraries, without the program: it is imported for this, and forgotten."""
    os.environ.update(QUIET)
    import importlib
    import pkgutil

    import librosa
    import numba  # noqa: F401
    import PySide6.QtTest  # noqa: F401
    import pytest  # noqa: F401

    import hz441
    for part in (librosa.stft, librosa.feature, librosa.beat, librosa.effects):
        assert part                                         # (librosa loads its parts when they are first asked for)
    for m in pkgutil.walk_packages(hz441.__path__, "hz441."):
        if not m.name.endswith("__main__"):
            with contextlib.suppress(ImportError):          # (what needs PyTorch)
                importlib.import_module(m.name)
    for name in [n for n in sys.modules if n.split(".")[0] == "hz441"]:
        del sys.modules[name]


def lines_of(where: str, now: dict[str, str]) -> tuple[str, range]:
    """The file and lines that `file` or `file::name` stands for."""
    file, _, name = where.partition("::")
    file = str((ROOT / file).resolve().relative_to(ROOT))
    if file not in now or not file.startswith(PROGRAM):
        raise ValueError(f"{file} is not a file of the program")
    if not name:
        return file, range(1, now[file].count("\n") + 2)
    for s in choose.statements(now[file]):
        if ".".join([*(n.name for n in s.within), getattr(s.node, "name", "")]) == name:
            return file, range(s.first, s.node.end_lineno + 1)
    raise ValueError(f"there is no {name} in {file}")


def places(where: list[str], now: dict[str, str], before: Callable[[], dict[str, str]] = committed) -> dict[str, set[int]]:
    """{file: the lines in which to plant}; without a place, those changed since the last commit."""
    out: dict[str, set[int]] = {}
    for w in where:
        file, numbers = lines_of(w, now)
        out.setdefault(file, set()).update(numbers)
    if not where:
        old = before()
        for file, text in now.items():
            if file.startswith(PROGRAM) and text != old.get(file) and (new := choose.changes(old.get(file, ""), text)[1]):
                out[file] = set(new)
    return out


def new_tests(before: dict[str, str], now: dict[str, str]) -> set[str]:
    """Those that were not there before: they are likely about what has changed."""
    def named(texts):
        return {"::".join([file, *(n.name for n in s.within), s.node.name]) for file, text in texts.items() if file.startswith("tests/test_")
                for s in choose.statements(text) if hasattr(s.node, "name")}

    changed = {file for file, text in now.items() if text != before.get(file)}
    return named({f: now[f] for f in changed}) - named({f: before[f] for f in changed & before.keys()})


def still_there(lines: Lines, now: dict[str, str], before: dict[str, str]) -> Lines:
    """Without the tests that have been taken out since they were noted. Those of a file that has changed since `before` with all their
    examples at once: these may have other names now, and pytest runs nothing at all if it does not find one."""
    known = {base(t) for t in choose.Chooser(lines, now, now).existing({t for tests in lines.lines.values() for t in tests})}
    seconds: dict[str, float] = {}
    ran: dict[str, dict[str, set[int]]] = {f: {} for f in lines.lines}

    def name(t: str) -> str:
        file = t.split("::")[0]
        return t if now.get(file) == before.get(file) else base(t)
    for t, long in lines.seconds.items():
        seconds[name(t)] = seconds.get(name(t), 0.0) + long
    for f, tests in lines.lines.items():
        for t, numbers in tests.items():
            if base(t) in known:
                ran[f].setdefault(name(t), set()).update(numbers)
    return Lines(lines.texts, seconds, {f: {t: sorted(numbers) for t, numbers in tests.items()} for f, tests in ran.items()})


def to_run(mistake: Mistake, lines: Lines, now: dict[str, str], enough: float = ENOUGH, first: Container[str] = ()) -> list[str]:
    """The tests that run it, those in `first` before the others, then the most to the point, and then whole files; no more than `enough`
    seconds."""
    s = choose.at(mistake.text, [mistake.line])[-1]
    tests = lines.tests_of(mistake.file, range(s.first, s.last + 1)) if s.function and not isinstance(s.node, choose.FUNCTION) else ()
    if tests:
        choice = choose.Choice(sorted(tests, key=lambda t: (base(t) not in first, lines.weight(t))))
    else:                                                   # a constant, a signature, or nothing is seen to run
        choice = choose.Chooser(lines, now, now | {mistake.file: mistake.planted}, each=1_000).choose()
    out, long = [], 0.0
    for t in choice.tests:
        long += lines.seconds.get(t, 0.0)
        if out and long > enough:
            return out
        out.append(t)
    return out + sorted(f for f in choice.files if not out or long + sum(s for t, s in lines.seconds.items() if t.startswith(f)) <= enough)


def shared_out(tests: Iterable[str], seconds: dict[str, float], groups: int) -> list[list[str]]:
    """The tests in groups that take about as long."""
    out: list[list[str]] = [[] for _ in range(groups)]
    long = [0.0] * groups
    for t in sorted(tests, key=lambda t: (-seconds.get(t, 0.0), t)):
        k = long.index(min(long))
        out[k].append(t)
        long[k] += seconds.get(t, 0.0) + 0.05
    return [g for g in out if g]


def without(tests: Iterable[str], seconds: dict[str, float], run: Callable = run_all) -> list[Try]:
    """Those of these tests that do not pass without a mistake either (the first of each group)."""
    groups = shared_out(tests, seconds, AT_ONCE)
    limit = LIMIT + 3 * max((sum(seconds.get(t, 0.0) for t in g) for g in groups), default=0.0)
    return [t for t in run([(None, g) for g in groups], lambda _i, _t: None, limit=limit) if t.what != "not noticed"]


def told(m: Mistake, t: Try) -> str:
    match t.what:
        case "noticed":
            return f"noticed by {t.by} ({t.said}): {m}"
        case "not noticed":
            return f"NOT NOTICED by {t.tests} tests: {m}"
        case "no test":
            return f"NO TEST runs {m}"
        case "stopped":
            return f"STOPPED after {t.seconds:.0f} s: {m}"
    return f"ENDED ({t.said}): {m}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Do the tests notice a mistake?")
    parser.add_argument("where", nargs="*", help="a file of the program, or file::name; without one, the lines changed since the last commit")
    parser.add_argument("--by-hand", type=Path, help="a Python file with MISTAKES = [(file, old text, new text), ...]")
    parser.add_argument("-n", type=int, default=60, help="how many (60)")
    parser.add_argument("--seed", type=int, default=0, help="which ones")
    parser.add_argument("--no-numbers", action="store_true", help="no numbers changed: in what paints, most are a matter of taste")
    parser.add_argument("--all", action="store_true", help="say also what was noticed, and by which test")
    options = parser.parse_args()

    began, now, lines = time.monotonic(), texts(), Lines.load()
    if not lines.lines:
        print("Nothing is known yet of what each test runs: run all of them once (.venv/bin/python -m pytest).")
        return 2
    try:
        if options.by_hand:
            planted = mistakes.by_hand(options.by_hand, now)
        else:
            could = [m for file, numbers in places(options.where, now).items() for m in mistakes.on_lines(mistakes.all_of(file, now[file]), numbers)
                     if not (options.no_numbers and m.is_number)]
            planted = mistakes.some_of(could, options.n, options.seed)
            print(f"{len(could)} mistakes can be made there; trying {len(planted)}.", flush=True)
    except ValueError as e:
        print(e)
        return 2
    try:
        before = committed()
    except subprocess.CalledProcessError:                   # (not in a Git repository)
        before = now
    lines, first = still_there(lines.brought_to(now), now, before), new_tests(before, now)
    jobs = [(m, to_run(m, lines, now, first=first)) for m in planted]
    load()
    tries = run_all(jobs, lambda i, t: print(told(planted[i], t), flush=True) if t.what != "noticed" or options.all else None)
    for m, t in zip(planted, tries):
        if t.what == "no test":
            print(told(m, t))

    anyway = without({t.by for t in tries if t.what == "noticed"}, lines.seconds)
    for t in anyway:
        print(f"WITHOUT A MISTAKE it is no better: {t.by or t.what} {t.said}")
    counts = Counter(t.what for t in tries)
    print(f"{counts.pop('noticed', 0)} of {len(tries)} noticed" + "".join(f", {n} {what}" for what, n in counts.items())
          + f"; {time.monotonic() - began:.0f} s" + (". What was noticed proves little: see above" if anyway else ""))
    return 0 if not anyway else 1


if __name__ == "__main__":
    sys.exit(main())

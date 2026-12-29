"""Planting mistakes and seeing whether the tests notice (`plant.py`)."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mistakes import Mistake
from plant import LIMIT, Try, judged, lines_of, new_tests, places, shared_out, still_there, to_run, told, without
from touched import Lines

HERE = Path(__file__).parent


# --- what became of a try -----------------------------------------------------------------------------

def result(code=0, ran=3, failed=()):
    return {"code": code, "ran": ran, "failed": [list(f) for f in failed]}


@pytest.mark.parametrize("what, given", [
    (Try("noticed", "t::a", "assert 1", 3, 2.0), (result(1, 3, [("t::a", "assert 1"), ("t::b", "")]), 0, False, 2.0)),
    (Try("not noticed", tests=3, seconds=2.0), (result(), 0, False, 2.0)),
    (Try("stopped", seconds=2.0), (None, -9, True, 2.0)),
    (Try("stopped", seconds=2.0), (None, 1, False, 2.0, "Timeout (0:00:30)!\nThread")),        # a test over its own limit: no proof
    (Try("ended", said="signal 11", seconds=2.0), (None, -11, False, 2.0)),
    (Try("ended", said="last words", seconds=2.0), (None, 70, False, 2.0, "first\nlast words\n")),
    (Try("ended", tests=0, seconds=2.0), (result(5, 0), 0, False, 2.0)),                       # no test was found
])
def test_judged(what, given):
    assert judged(*given) == what


def test_told():
    mistake = Mistake("f.py", "a < b", 2, 3, "<=")
    place = "f.py:1: < → <=   in: a < b"
    assert [told(mistake, t) for t in (Try("noticed", "t::a", "why"), Try("not noticed", tests=7), Try("no test"), Try("stopped", seconds=9.6),
                                       Try("ended", said="signal 11"))] == [
        f"noticed by t::a (why): {place}", f"NOT NOTICED by 7 tests: {place}", f"NO TEST runs {place}", f"STOPPED after 10 s: {place}",
        f"ENDED (signal 11): {place}"]


# --- the copies -----------------------------------------------------------------------------------------

def a_child(mistake, tests, folder, first_only):
    """Instead of running tests."""
    match tests[0]:
        case "good" | "bad":
            (folder / "result.json").write_text(json.dumps(result(failed=[("t", "")] if tests[0] == "bad" else [])))
        case "slow":
            time.sleep(60)
        case "breaks":
            raise RuntimeError("broken")
        case "leaves":                                                  # a process of its own that goes on
            Path(tests[1]).write_text(str(subprocess.Popen(["sleep", "60"]).pid))
            (folder / "result.json").write_text(json.dumps(result()))


@pytest.fixture
def split():
    """In a process without a window: one that has them must not be split."""
    def split(jobs, **options):
        code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import plant, test_plant\n"
                "told = []\n"
                "out = plant.run_all([(None, t) for t in json.loads(sys.argv[2])], lambda i, t: told.append(i), child=test_plant.a_child, "
                "**json.loads(sys.argv[3]))\n"
                "print(json.dumps([[t.what for t in out], told]))")
        r = subprocess.run([sys.executable, "-c", code, str(HERE), json.dumps(jobs), json.dumps(options)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout.splitlines()[-1])

    return split


def test_each_in_a_copy(split):
    what, told = split([["good"], [], ["bad"], ["breaks"], ["good"]], at_once=2)
    assert what == ["not noticed", "no test", "noticed", "ended", "not noticed"]
    assert sorted(told) == [0, 2, 3, 4]


def test_one_that_does_not_end(split):
    began = time.monotonic()
    assert split([["slow"], ["good"]], limit=0.3)[0] == ["stopped", "not noticed"]
    assert time.monotonic() - began < 20


def test_nothing_goes_on_afterwards(split, tmp_path):
    split([["leaves", str(tmp_path / "pid")]])
    pid = int((tmp_path / "pid").read_text())
    deadline = time.monotonic() + 5
    while _runs(pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not _runs(pid)


def _runs(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


# --- where, and with which tests ---------------------------------------------------------------------------

WALK, TEST = "src/hz441/walk.py", "tests/test_walk.py"
NOW = {WALK: "A = 1\n\n\nclass Walk:\n    def stop(self):\n        self.a = 1\n\n    def go(self):\n        self.a = 2\n", TEST: "def test_a(): 1\ndef test_b(): 2\ndef test_c(): 3\n"}
T = [f"{TEST}::test_{x}" for x in "abc"]


def test_where():
    assert lines_of(WALK, NOW) == (WALK, range(1, 11))
    assert lines_of(f"{WALK}::Walk.stop", NOW) == (WALK, range(5, 7))
    assert lines_of(f"{WALK}::Walk", NOW) == (WALK, range(4, 10))
    for wrong in ("src/hz441/none.py", f"{WALK}::stop", TEST):
        with pytest.raises(ValueError):
            lines_of(wrong, NOW)


def test_several_places_and_what_has_changed():
    assert places([f"{WALK}::Walk.stop", f"{WALK}::Walk.go"], NOW) == {WALK: {5, 6, 8, 9}}
    before = NOW | {WALK: NOW[WALK].replace("a = 2", "a = 3"), TEST: ""}
    assert places([], NOW, lambda: before) == {WALK: {9}}
    assert places([], NOW, lambda: NOW) == {}


def test_all_the_tests_of_a_line_up_to_a_time():
    lines = Lines(NOW, dict(zip(T, (3.0, 1.0, 2.0))), {WALK: {t: [6] for t in T}})
    start = NOW[WALK].index("a = 1\n\n    def go")
    mistake = Mistake(WALK, NOW[WALK], start, start + 5, "a = 9")
    assert to_run(mistake, lines, NOW, 100) == [T[1], T[2], T[0]]
    assert to_run(mistake, lines, NOW, 3.5) == [T[1], T[2]]
    assert to_run(mistake, lines, NOW, 0.1) == [T[1]]                                # one at least


def test_new_tests_first():
    old = {"tests/test_a.py": "def test_one():\n    pass\n\n\nclass TestIt:\n    def test_two(self):\n        pass\n", "tests/help.py": ""}
    now = old | {"tests/test_a.py": old["tests/test_a.py"].replace("pass", "ok", 1) + "\n    def test_three(self):\n        pass\n",
                 "tests/test_b.py": "def test_one(): pass\n", "tests/help.py": "def test_no(): pass\n"}
    assert new_tests(old, now) == {"tests/test_a.py::TestIt::test_three", "tests/test_b.py::test_one"} and new_tests(now, now) == set()
    tests = {"tests/a.py::x": 3.0, "tests/a.py::y": 1.0, "tests/a.py::z[1]": 5.0, "tests/a.py::z[2]": 4.0}
    lines = Lines(NOW, tests, {WALK: {t: [6] for t in tests}})
    start = NOW[WALK].index("a = 1\n\n    def go")
    assert to_run(Mistake(WALK, NOW[WALK], start, start + 5, "a = 9"), lines, NOW, 10, {"tests/a.py::z"}) == [
        "tests/a.py::z[2]", "tests/a.py::z[1]", "tests/a.py::y"]


def test_a_test_that_was_taken_out():
    now = {"tests/test_a.py": "def test_one(x):\n    pass\n", WALK: ""}
    lines = Lines(now, {}, {WALK: {"tests/test_a.py::test_one[3]": [1], "tests/test_a.py::test_gone": [1], "tests/test_b.py::test_one": [2]}})
    assert still_there(lines, now, now).lines == {WALK: {"tests/test_a.py::test_one[3]": [1]}}


def test_a_test_with_other_examples():
    """Those noted may not be there any more: all it has are run."""
    now = {"tests/test_a.py": "def test_one(x):\n    pass\n", "tests/test_b.py": "def test_two(x):\n    pass\n", WALK: ""}
    one, two = "tests/test_a.py::test_one", "tests/test_b.py::test_two"
    lines = Lines(now, {f"{one}[3]": 2.0, f"{one}[4]": 1.0, f"{two}[5]": 4.0}, {WALK: {f"{one}[3]": [2, 1], f"{one}[4]": [1, 7], f"{two}[5]": [1]}})
    found = still_there(lines, now, now | {"tests/test_a.py": "def test_one(y):\n    pass\n"})
    assert found.lines == {WALK: {one: [1, 2, 7], f"{two}[5]": [1]}} and found.seconds == {one: 3.0, f"{two}[5]": 4.0}


def test_the_tests_of_a_constant():
    now = NOW | {WALK: NOW[WALK].replace("self.a = 1", "self.a = A")}
    lines = Lines(now, dict.fromkeys(T, 1.0), {WALK: {T[0]: [6], T[1]: [9]}})
    assert to_run(Mistake(WALK, now[WALK], 4, 5, "2"), lines, now, 100) == [T[0]]


def test_the_run_without_a_mistake():
    seconds = {"a": 5.0, "b": 3.0, "c": 3.0, "d": 0.1}
    assert shared_out("abcd", seconds, 2) == [["a", "d"], ["b", "c"]]
    assert shared_out("a", seconds, 9) == [["a"]] and shared_out("", seconds, 9) == []
    asked = []

    def run(jobs, _tell, limit):
        asked.append((jobs, limit))
        return [Try("not noticed"), Try("noticed", "b"), Try("stopped")]

    assert without("abc", seconds, run) == [Try("noticed", "b"), Try("stopped")]        # one that was only stopped proves nothing either
    (jobs, limit), = asked
    assert jobs == [(None, ["a"]), (None, ["b"]), (None, ["c"])] and limit == LIMIT + 15


# --- the whole, in a small project ---------------------------------------------------------------------------

SUMS = """\
LIMIT = 10


def capped(x):
    if x > LIMIT:
        return LIMIT
    return x


def nobody():
    return 3
"""
TESTS = """\
import os
from hz441.sums import capped


def test_small():
    assert capped(3) == 3


def test_large():
    assert capped(20) == 10


def test_that_fails_when_planted():
    assert not (os.environ.get("HZ441_PLANTED") and os.path.exists("flaky")) and capped(1) is not None
"""
CONFTEST = """\
import touched
_times = {}
def pytest_configure(config): touched.plug_in(config, _times)
def pytest_runtest_logreport(report): _times[report.nodeid] = _times.get(report.nodeid, 0) + report.duration
"""


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    root = tmp_path_factory.mktemp("small")
    files = {"src/hz441/__init__.py": "", "src/hz441/sums.py": SUMS, "tests/test_sums.py": TESTS, "tests/conftest.py": CONFTEST}
    files |= {f"tests/{name}.py": (HERE / f"{name}.py").read_text() for name in ("changed", "choose", "touched", "plant", "mistakes")}
    for file, text in files.items():
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text(text)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "HZ441_"))} | {"PYTHONPATH": str(root / "src")}

    def run(*what):
        r = subprocess.run([sys.executable, *what], cwd=root, env=env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    code, said = run("-m", "pytest", "-q", "-n", "0", "tests")
    assert code == 0, said

    class Small:
        folder = root

        def plant(self, *options):
            return run("tests/plant.py", *options)

        def by_hand(self, *mistakes):
            (root / "m.py").write_text(f"MISTAKES = {[('src/hz441/sums.py', *m) for m in mistakes]!r}")
            return run("tests/plant.py", "--by-hand", "m.py", "--all")

    return Small()


@pytest.mark.slow("runs the command in a project of its own")
def test_noticed_or_not(small):
    code, said = small.by_hand(("return x", "return -x"), ("x > LIMIT", "x >= LIMIT"), ("LIMIT = 10", "LIMIT = 11"), ("return 3", "return 4"),
                               ("def capped", "1 / 0\n\n\ndef capped"))
    assert code == 0, said
    lines = [x for x in said.splitlines() if "src/hz441/sums.py" in x]
    find = lambda text: next(x for x in lines if text in x)
    assert find("return x →").startswith("noticed by tests/test_sums.py::test_small (assert -3 == 3")
    assert find("x > LIMIT →").startswith("NOT NOTICED by 3 tests")
    assert find("LIMIT = 10 →").startswith("noticed by tests/test_sums.py::test_large")     # a constant, planted as the program is imported
    assert "return 3 →" in find("return 3 →") and find("return 3 →").startswith(("NOT NOTICED", "NO TEST"))
    assert find("def capped →").startswith("noticed by")                                    # it cannot even be imported
    assert "3 of 5 noticed" in said and "WITHOUT" not in said


def test_the_program_on_the_disk_stays(small):
    small.by_hand(("return x", "return -x"))
    assert (small.folder / "src/hz441/sums.py").read_text() == SUMS


@pytest.mark.slow("runs the command in a project of its own")
def test_a_test_that_fails_anyway(small):
    (small.folder / "flaky").touch()
    try:
        code, said = small.by_hand(("LIMIT = 10", "LIMIT = 10 + 0"))
    finally:
        (small.folder / "flaky").unlink()
    assert code == 1 and "WITHOUT A MISTAKE it is no better: tests/test_sums.py::test_that_fails_when_planted" in said


@pytest.mark.slow("runs the command in a project of its own")
def test_made_by_themselves(small):
    code, said = small.plant("src/hz441/sums.py::capped", "-n", "4")
    assert code == 0 and "5 mistakes can be made there; trying 4." in said and "of 4 noticed" in said, said


@pytest.mark.slow("runs the command in a project of its own")
def test_without_numbers(small):
    code, said = small.plant("src/hz441/sums.py", "--no-numbers")
    assert code == 0 and "6 mistakes can be made there" in said, said           # of 8: not 10 and 3


def test_a_place_that_is_not_there(small):
    code, said = small.plant("src/hz441/sums.py::none")
    assert code == 2 and "there is no none" in said and "Traceback" not in said


@pytest.mark.skipif(not shutil.which("git"), reason="git is not installed")
def test_nothing_has_changed(small):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for what in (["init", "-q"], ["add", "src", "tests"], ["commit", "-qm", "one"]):
        subprocess.run([*git, *what], cwd=small.folder, check=True, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
    code, said = small.plant()
    assert code == 0 and "0 mistakes can be made there" in said, said

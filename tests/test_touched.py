"""Which lines each test runs (`touched.py`): noted, kept and carried over to a changed program. In a small project of its own."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import touched
from touched import Lines, Standing, carried

PROGRAM = """\
FACTOR = 2


def twice(x):
    if x < 0:
        return 0
    return FACTOR * x


def shared():
    return 5


def never():
    return 1
"""
TESTS = """\
import pytest
from hz441.sums import shared, twice


@pytest.fixture(scope="module")
def five():
    return shared()


def test_up():
    assert twice(1) == 2


@pytest.mark.parametrize("x", [-1, -2])
def test_down(x):
    assert twice(x) == 0


def test_five(five):
    assert five == 5


def test_five_again(five):
    assert five > 4


@pytest.fixture(scope="module")
def six():
    return shared() + 1


def test_both(five, six):
    assert twice(five) > six


def test_six(six):
    assert six == 6


@pytest.fixture
def own(request):
    return twice(-1 if request.node.name == "test_own_down" else 1)


def test_own_down(own):
    assert own == 0


def test_own_up(own):
    assert own == 2
"""
CONFTEST = """\
import touched
times = {}
def pytest_configure(config): touched.plug_in(config, times)
def pytest_configure_node(node): node.workerinput["lines"] = node.config.pluginmanager.hasplugin("441hz-keeper")
def pytest_runtest_logreport(report): times[report.nodeid] = times.get(report.nodeid, 0) + report.duration
"""


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A project with this recorder. `run(...)` runs its tests; what was noted is then in `small.lines`."""
    root = tmp_path_factory.mktemp("small")
    for file, text in (("src/hz441/__init__.py", ""), ("src/hz441/sums.py", PROGRAM), ("tests/test_sums.py", TESTS),
                       ("tests/conftest.py", CONFTEST), ("tests/touched.py", Path(touched.__file__).read_text())):
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text(text)

    class Small:
        folder = root / ".pytest_cache" / "441hz"
        lines = property(lambda self: Lines.load(self.folder))
        standing = property(lambda self: Standing.load(self.folder))

        def run(self, *what, noted=False):
            env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", touched.RECORD))} | {
                "PYTHONPATH": str(root / "src"),
                "PYTHONDONTWRITEBYTECODE": "1"}         # (a change of the same length within the same second would not be seen)
            return subprocess.run([sys.executable, "-m", "pytest", "-q", *what], cwd=root, capture_output=True, text=True,
                                  env=env | ({touched.RECORD: "1"} if noted else {})).returncode

        def write(self, file, text):
            (root / file).write_text(text)

    return Small()


SUMS, T = "src/hz441/sums.py", "tests/test_sums.py::"


@pytest.mark.parametrize("workers", ["0", "2"])
def test_each_test_has_its_lines(small, workers):
    assert small.run("-n", workers, "tests") == 0
    assert small.lines.lines == {SUMS: {f"{T}test_up": [5, 7], f"{T}test_down[-1]": [5, 6], f"{T}test_down[-2]": [5, 6],
                                        f"{T}test_five": [11], f"{T}test_five_again": [11],         # (what a shared fixture ran)
                                        f"{T}test_both": [5, 7, 11], f"{T}test_six": [11],
                                        f"{T}test_own_down": [5, 6], f"{T}test_own_up": [5, 7]}}    # (a fixture of each test's own)
    assert set(small.lines.seconds) == set(small.lines.lines[SUMS])
    assert small.lines.texts[SUMS] == PROGRAM == small.standing.texts[SUMS]


def test_only_a_run_of_everything_is_noted(small):
    small.run("-n", "0", "tests")
    before = (small.folder / "touched.json").read_bytes()
    for some in (["tests/test_sums.py"], ["tests", "-k", "up"], ["tests", "--deselect", f"{T}test_up"]):
        assert small.run("-n", "0", *some) == 0
    assert (small.folder / "touched.json").read_bytes() == before


def test_a_run_that_is_asked_to_note(small):
    small.run("-n", "0", "tests")
    small.write(SUMS, "# moved\n" + PROGRAM)
    try:
        assert small.run("-n", "0", f"{T}test_up", noted=True) == 0
        lines = small.lines.lines[SUMS]
        assert lines[f"{T}test_up"] == [6, 8] and lines[f"{T}test_five"] == [12]        # noted anew, and carried over
        assert json.loads((small.folder / "last.json").read_text()) == {"ran": [f"{T}test_up"], "failed": []}
        assert small.standing.texts[SUMS] == PROGRAM                                    # (for the command to say)
    finally:
        small.write(SUMS, PROGRAM)


def test_a_run_with_a_failure(small):
    small.run("-n", "0", "tests")
    small.write(SUMS, PROGRAM.replace("return 0", "return 9"))
    try:
        assert small.run("-n", "2", "tests") == 1
        assert sorted(small.standing.failed) == [f"{T}test_down[-1]", f"{T}test_down[-2]", f"{T}test_own_down"]
        assert small.standing.texts[SUMS] == PROGRAM                                    # the last time that all was well
    finally:
        small.write(SUMS, PROGRAM)
    assert small.run("-n", "0", "tests") == 0
    assert small.standing.failed == []


def test_a_run_cut_short_forgets_nothing(small):
    small.run("-n", "0", "tests")
    small.write(SUMS, PROGRAM.replace("FACTOR * x", "9"))
    try:
        assert small.run("-n", "0", "tests", "-x") != 0
        assert f"{T}test_five" in small.lines.lines[SUMS]
    finally:
        small.write(SUMS, PROGRAM)


# --- carried over ---------------------------------------------------------------------------------

@pytest.mark.parametrize("new, becomes", [
    ("a\nb\nc\nd", {1: [1], 2: [2], 3: [3], 4: [4]}),
    ("a\nnew\nb\nc\nd", {1: [1], 2: [3], 3: [4], 4: [5]}),
    ("a\nd", {1: [1], 4: [2]}),
    ("a\nB\nc\nd", {1: [1], 2: [2], 3: [3], 4: [4]}),
    ("a\nB\nC\nd", {1: [1], 2: [2], 3: [3], 4: [4]}),
    ("a\nB\nBB\nc\nd", {1: [1], 2: [2, 3], 3: [4], 4: [5]}),
])
def test_carried(new, becomes):
    assert {k: list(v) for k, v in carried("a\nb\nc\nd", new).items()} == becomes


def test_lines_of_a_changed_program():
    lines = Lines({"p": "a\nb", "gone": "a"}, {"t": 1.0}, {"p": {"t": [1, 2]}, "gone": {"t": [1]}})
    now = lines.brought_to({"p": "new\na\nb"})
    assert now.lines == {"p": {"t": [2, 3]}} and now.seconds == {"t": 1.0}
    assert lines.lines["p"] == {"t": [1, 2]}


class TestWithARun:
    lines = Lines({}, {"a": 1.0, "b": 2.0}, {"p": {"a": [1], "b": [2]}, "q": {"a": [3]}})

    def test_in_place_of_what_it_ran_before(self):
        now = self.lines.with_run({"a": {"p": [7]}}, {"a": 5.0}, everything=False)
        assert now.lines == {"p": {"a": [7], "b": [2]}, "q": {}} and now.seconds == {"a": 5.0, "b": 2.0}

    def test_of_everything(self):
        now = self.lines.with_run({"a": {"p": [7]}}, {"a": 5.0}, everything=True)
        assert now.lines == {"p": {"a": [7]}} and now.seconds == {"a": 5.0}


def test_most_to_the_point():
    lines = Lines({}, {"quick": 0.1, "slow": 2.0, "wide": 0.1}, {"p": {"quick": [1, 2], "slow": [1, 2], "wide": [1, 2]}, "q": {"wide": list(range(50))}})
    assert sorted(["wide", "slow", "quick"], key=lines.weight) == ["quick", "slow", "wide"]
    assert lines.tests_of("p", [2, 9]) == {"quick", "slow", "wide"} and lines.tests_of("q", range(100, 200)) == set()


class TestStanding:
    before = Standing({"p": "old"}, ["a", "b[1]"])

    def test_all_well(self):
        after = self.before.after(["a", "b[1]"], [], {"p": "new"}, done=True)
        assert after == Standing({"p": "new"}, [])

    def test_one_that_failed_was_not_run(self):
        assert self.before.after(["a"], [], {"p": "new"}, done=True) == Standing({"p": "old"}, ["b[1]"])

    def test_one_that_failed_is_gone(self):
        """Renamed or removed since: after a run of every test nobody waits for it."""
        assert self.before.after(["a"], [], {"p": "new"}, done=True, everything=True) == Standing({"p": "new"}, [])
        assert self.before.after(["a"], ["a"], {"p": "new"}, done=True, everything=True) == Standing({"p": "old"}, ["a"])

    def test_cut_short(self):
        assert self.before.after(["a", "b[1]"], [], {"p": "new"}, done=False) == Standing({"p": "old"}, [])

    def test_another_fails(self):
        assert self.before.after(["a", "b[1]", "c"], ["c"], {"p": "new"}, done=True) == Standing({"p": "old"}, ["c"])

    def test_all_the_examples_of_one_that_failed(self):
        assert Standing({}, ["b"]).after(["b[1]", "b[2]"], ["b[2]"], {}, done=True).failed == ["b[2]"]

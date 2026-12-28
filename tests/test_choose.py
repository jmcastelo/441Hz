"""Which tests are chosen for a change (`choose.py`), in a small made-up program whose lines were noted by hand."""

import pytest

import choose
from choose import Chooser, not_run, ranges, runnable
from touched import Lines

SUMS, USE, HELPERS, T, A = "src/hz441/sums.py", "src/hz441/use.py", "tests/helpers.py", "tests/test_sums.py", "tests/test_all.py"
PROGRAM = {
    SUMS: """\
from numba import njit
FACTOR = 2
LARGE = FACTOR * 100


def twice(x, most=9):
    # a remark
    if x < 0:
        return 0
    y = FACTOR * x
    return min(y, most)


@njit(cache=True)
def _fast(x):
    y = x + 1
    return y


def large(x):
    return x > LARGE


class Sum:
    start = 0

    def add(self, x):
        self.total = self.start + x


def nobody():
    return 3
""",
    USE: """\
from .sums import _fast, twice


def use(x):
    a = twice(x)
    return a


def quick(x):
    return _fast(x)
""",
    HELPERS: """\
def one():
    return 1


def two():
    return one() + 1
""",
    T: """\
import pytest
from helpers import two
from hz441 import sums


def small():
    return 1


def smaller():
    return small() - 1


@pytest.fixture
def three():
    return 3


def test_up(three):
    assert sums.twice(three)


@pytest.mark.parametrize("x", [1, 2])
def test_down(x):
    assert smaller() < x


class TestMore:
    limit = 3

    def test_a(self):
        assert two() < self.limit

    def test_b(self):
        assert True
""",
    A: "def test_all():\n    pass\n",
}
UP, DOWN, MORE, ALL = f"{T}::test_up", f"{T}::test_down", f"{T}::TestMore::test_a", f"{A}::test_all"


def lines(**more):
    """{file: {test: lines}}: what the tests of the made-up program ran."""
    return Lines(PROGRAM, dict.fromkeys([UP, f"{DOWN}[1]", f"{DOWN}[2]", MORE, ALL], 0.1), {
        SUMS: {UP: [8, 10, 11], f"{DOWN}[1]": [8, 9], f"{DOWN}[2]": [8, 9], MORE: [21], ALL: [8, 10, 11, 21, 28]},
        USE: {ALL: [5, 6, 10]}} | more)


def after(file, old, new, noted=None):
    """What is chosen when `old` becomes `new` in this file."""
    assert PROGRAM[file].count(old) == 1
    now = PROGRAM | {file: PROGRAM[file].replace(old, new)}
    return Chooser(noted or lines(), PROGRAM, now).choose()


# --- the program ------------------------------------------------------------------------------------

def test_nothing_has_changed():
    assert Chooser(lines(), PROGRAM, PROGRAM).choose() == choose.Choice()


@pytest.mark.parametrize("old, new, tests", [
    ("return 0", "return 1", {f"{DOWN}[1]", f"{DOWN}[2]"}),                             # the tests that ran the line
    ("    if x < 0:\n        return 0\n", "", {UP, f"{DOWN}[1]", f"{DOWN}[2]", ALL}),     # lines that are gone
    ("y = FACTOR * x\n", "y = FACTOR * x\n    y += 1\n", {UP, ALL}),                    # a new one: those of its neighbours
    ("# a remark", "# another remark", set()),
    ("twice(x, most=9)", "twice(x, most=8)", {UP, f"{DOWN}[1]", f"{DOWN}[2]", ALL}),    # a signature: also those of the callers
    ("LARGE = FACTOR * 100", "LARGE = 300", {MORE, ALL}),                               # a constant: those of the lines that use it
    ("FACTOR = 2", "FACTOR = 3", {UP, MORE, ALL}),                                      # and of what is made of it
    ("LARGE = FACTOR * 100\n", "", {MORE, ALL}),                                        # also one that is gone
    ("start = 0", "start = 1", {ALL}),
    ("def _fast(x)", "def _fast(x, z=1)", {ALL}),
    ("def twice(x, most=9):\n", "def twice(x, most=9):\n    x = int(x)\n", {UP, f"{DOWN}[1]", f"{DOWN}[2]", ALL}),
])
def test_a_change_of_the_program(old, new, tests):
    choice = after(SUMS, old, new)
    assert set(choice.tests) == tests and not choice.files and not choice.everything


def test_the_most_to_the_point_first():
    assert after(SUMS, "return min(y, most)", "return y").tests == [UP, ALL]


def test_no_more_than_five_for_a_statement():
    many = {f"{A}::test_all[{i}]": [8] + [9] * (i > 3) for i in range(20)}
    noted = Lines(PROGRAM, dict.fromkeys(many, 0.1), {SUMS: many, USE: {t: [5] * i for i, t in enumerate(many)}})
    assert after(SUMS, "if x < 0", "if x < 1", noted).tests == list(many)[:choose.EACH]


def test_compiled_code_is_not_seen_to_run():
    """Those of the lines that call it, and the file of its area."""
    choice = after(SUMS, "y = x + 1", "y = x + 2")
    assert choice.tests == [ALL] and choice.files == {T}


def test_compiled_code_that_calls_more_of_it():
    """The callers of the callers, up to a line that is seen to run."""
    then = PROGRAM | {SUMS: PROGRAM[SUMS] + "\n\n@njit\ndef _faster(x):\n    return x\n", USE: PROGRAM[USE] + "\n\ndef both(x):\n    return quick(x)\n"}
    then[SUMS] = then[SUMS].replace("y = x + 1", "y = _faster(x)")
    noted = Lines(then, {ALL: 0.1, UP: 0.1}, {SUMS: {UP: [8]}, USE: {ALL: [14]}})       # (not even `quick` is seen)
    assert Chooser(noted, then, then | {SUMS: then[SUMS].replace("return x\n", "return -x\n")}).choose().tests == [ALL]


def test_a_name_that_others_use_too():
    """`start` of a file that has nothing to do with this one."""
    then = PROGRAM | {"src/hz441/other.py": "def f(song):\n    return song.start\n"}
    noted = lines(**{"src/hz441/other.py": {UP: [2]}})
    noted.texts = then
    assert Chooser(noted, then, then | {SUMS: PROGRAM[SUMS].replace("start = 0", "start = 1")}).choose().tests == [ALL]


def test_a_text_that_explains():
    then = PROGRAM | {USE: 'def use():\n    """What it does."""\n    return 1\n'}
    now = then | {USE: then[USE].replace("What it does.", "Does it.")}
    assert Chooser(Lines(then, {ALL: 0.1}, {USE: {ALL: [3]}}), then, now).choose() == choose.Choice()


@pytest.mark.parametrize("old, new", [("return 3", "return 4"), ("def nobody()", "def nobody(x)")])
def test_what_no_test_runs(old, new):
    choice = after(SUMS, old, new)
    assert choice.tests == [] and choice.files == {T}


def test_the_file_of_an_area_goes_by_its_name_first():
    """Also when the tests of another one run more of it."""
    assert after(SUMS, "return 3", "return 4", lines(**{SUMS: {ALL: [8, 10, 11, 21, 28], UP: [8]}})).files == {T}


def test_the_file_of_an_area_goes_by_what_it_runs():
    """`use.py` has no test file of its own name."""
    assert after(USE, "_fast(x)", "_fast(x + 1)", lines(**{USE: {ALL: [5, 6], UP: [5]}})).files == {A}


def test_lines_moved_since_they_were_noted():
    then = PROGRAM | {SUMS: "# one more line\n" + PROGRAM[SUMS]}
    now = PROGRAM | {SUMS: then[SUMS].replace("return 0", "return 1")}
    assert set(Chooser(lines(), then, now).choose().tests) == {f"{DOWN}[1]", f"{DOWN}[2]"}


def test_new_and_deleted_files():
    new = "src/hz441/new.py"
    assert Chooser(lines(), PROGRAM, PROGRAM | {new: "def f():\n    return 1\n"}).choose() == choose.Choice()
    without = {f: t for f, t in PROGRAM.items() if f != USE}
    assert Chooser(lines(), PROGRAM, without).choose().tests == [ALL]


# --- the tests ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("old, new, tests", [
    ("assert sums.twice(three)", "assert sums.twice(4)", {UP}),
    ("assert smaller() < x", "assert smaller() <= x", {DOWN}),                      # all its examples
    ("return 3", "return 4", {UP}),                                                 # a fixture
    ("return 1", "return 0", {DOWN}),                                               # through another function
    ("limit = 3", "limit = 4", {f"{T}::TestMore"}),
    ("[1, 2]", "[1, 3]", {DOWN}),
    ("        assert True\n", "        assert True\n\n    def test_c(self):\n        pass\n", {f"{T}::TestMore::test_c"}),
])
def test_a_change_of_the_tests(old, new, tests):
    choice = after(T, old, new)
    assert set(choice.tests) == tests and not choice.files


def test_a_function_within_a_test():
    then = PROGRAM | {A: "def test_all():\n    def inner():\n        return 1\n    inner()\n"}
    assert Chooser(lines(), then, then | {A: then[A].replace("1", "2")}).choose().tests == [ALL]


def test_a_helper():
    assert after(HELPERS, "return 1", "return 2").tests == [MORE]                   # through `two`


def test_a_new_helper_concerns_nobody():
    assert after(HELPERS, "def two", "def new():\n    pass\n\n\ndef two").tests == []


@pytest.mark.parametrize("uses, everything", [("from helpers import two\ntwo()\n", HELPERS), ("import helpers\n", "")])
def test_a_helper_that_every_test_needs(uses, everything):
    then = PROGRAM | {"tests/conftest.py": uses}
    now = then | {HELPERS: PROGRAM[HELPERS].replace("return 1", "return 2")}
    assert Chooser(lines(), then, now).choose().everything == everything


def test_conftest():
    assert Chooser(lines(), PROGRAM, PROGRAM | {"tests/conftest.py": "x = 1"}).choose().everything == "tests/conftest.py"


def test_tests_that_are_gone():
    """A test that was noted, but has another name now."""
    now = PROGRAM | {T: PROGRAM[T].replace("test_up", "test_upwards"), SUMS: PROGRAM[SUMS].replace("return min(y, most)", "return y")}
    assert set(Chooser(lines(), PROGRAM, now).choose().tests) == {f"{T}::test_upwards", ALL}


# --- what no test runs ----------------------------------------------------------------------------------

def test_runnable_lines():
    """Within functions; not the head of one, a remark, or what Numba compiles."""
    assert runnable(PROGRAM[SUMS]) == {8, 9, 10, 11, 21, 28, 32}
    assert runnable("class A:\n    x: int = 1\n\n    def f(self):\n        '''What it does.'''\n        g(1,\n          2)\n") == {6, 7}


def test_changed_lines_that_no_test_runs():
    now = PROGRAM | {SUMS: PROGRAM[SUMS].replace("return 3", "return 4").replace("return 0", "return 1").replace("start = 0", "start = 1")}
    assert not_run(lines(), PROGRAM, now) == {SUMS: [32]}
    assert not_run(lines(), PROGRAM, PROGRAM) == {}
    assert not_run(lines(), PROGRAM, PROGRAM | {T: PROGRAM[T].replace("return 3", "return 4")}) == {}      # (only of the program)


@pytest.mark.parametrize("numbers, text", [([3], "3"), ([3, 4, 5, 9], "3–5, 9"), ([1, 3], "1, 3")])
def test_ranges(numbers, text):
    assert ranges(numbers) == text


def test_statements_of_a_line():
    text = "try:\n    a = 1\nexcept E:\n    b = (1,\n         2)\nif a:\n    c = 1\nelse:\n    d = 1\n"
    assert [[s.first for s in choose.at(text, [n])] for n in range(1, 10)] == [[1], [2], [], [4], [4], [6], [7], [], [9]]

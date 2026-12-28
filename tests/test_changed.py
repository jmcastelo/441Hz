"""The command that tests what has changed (`changed.py`): what ty reports anew, the order of the tests, and the whole of it in a small
project of its own."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import changed
import touched
from changed import beyond, in_order, lasts
from choose import Choice

HERE = Path(__file__).parent


@pytest.mark.parametrize("now, new", [
    ([("a", 9, "x")], []),                                          # the line has moved
    ([("a", 1, "x"), ("a", 5, "x")], [("a", 5, "x")]),              # the same words twice
    ([("b", 1, "x")], [("b", 1, "x")]),
    ([], []),
])
def test_reports_that_were_not_there_before(now, new):
    assert beyond([["a", 1, "x"]], now) == new                      # (as they come from the disk)


def test_in_order():
    choice = Choice(["a::1", "b::1", "c::1[x]", "c::2"], {"b"})
    assert in_order(choice, ["z::1", "c::1"]) == ["z::1", "c::1", "a::1", "c::2", "b"]


def test_how_long_they_take():
    seconds = {"a::1[x]": 1.0, "a::1[y]": 2.0, "a::10": 4.0, "b::C::1": 8.0}
    assert [lasts([w], seconds) for w in ("a::1", "a::1[y]", "a", "b", "b::C", "c")] == [3, 2, 7, 8, 8, 0]


# --- the whole ----------------------------------------------------------------------------------------

SUMS = """\
FACTOR = 2


def twice(x):
    return FACTOR * x


def half(x):
    return x / 2
"""
TESTS = """\
from hz441.sums import half, twice


def test_twice():
    assert twice(1) == 2


def test_half():
    assert half(2) == 1
"""
CONFTEST = """\
import touched

_times = {}


def pytest_configure(config):
    touched.plug_in(config, _times)


def pytest_runtest_logreport(report):
    _times[report.nodeid] = _times.get(report.nodeid, 0) + report.duration
"""


@pytest.fixture
def small(tmp_path):
    """A project under git, all of whose tests have passed once."""
    files = {"src/hz441/__init__.py": "", "src/hz441/sums.py": SUMS, "tests/test_sums.py": TESTS, ".gitignore": ".*\n__pycache__\n",
             "pyproject.toml": "[project]\nname = 'small'\nversion = '1'\nrequires-python = '>=3.12'\n[tool.ruff.lint]\nselect = ['F', 'E9']\n",
             "tests/conftest.py": CONFTEST}
    files |= {f"tests/{name}.py": (HERE / f"{name}.py").read_text() for name in ("changed", "choose", "touched")}
    for file, text in files.items():
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text(text)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "GIT_", touched.RECORD))} | {
        "PYTHONPATH": str(tmp_path / "src"), "PYTHONDONTWRITEBYTECODE": "1"}

    def run(*what):
        r = subprocess.run(what, cwd=tmp_path, env=env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    class Small:
        sums, tests = tmp_path / "src/hz441/sums.py", tmp_path / "tests/test_sums.py"

        def command(self, *options):
            return run(sys.executable, "tests/changed.py", *options)

    (tmp_path / ".venv").symlink_to(sys.prefix)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    assert run(*git, "init", "-q")[0] == run(*git, "add", ".")[0] == run(*git, "commit", "-qm", "one")[0] == 0
    code, said = run(sys.executable, "-m", "pytest", "-q", "-n", "0", "tests")
    assert code == 0, said
    return Small()


needs_ty = pytest.mark.skipif(not shutil.which("ty", path=str(Path(sys.executable).parent)), reason="ty is not installed")


@pytest.mark.slow("runs the command in a project of its own")
def test_from_a_mistake_to_its_repair(small):
    code, said = small.command()
    assert code == 0 and "nothing has changed" in said, said

    small.sums.write_text(SUMS.replace("x / 2", "x / 3"))
    code, said = small.command("--list")
    assert code == 0 and "tests/test_sums.py::test_half" in said and "test_twice" not in said, said
    code, said = small.command()
    assert code == 1 and "FAILED tests/test_sums.py::test_half" in said and "1 failed" in said, said

    small.sums.write_text(SUMS.replace("* x", "* x * 1").replace("x / 2", "x / 3"))        # it goes on failing, and comes first
    code, said = small.command("--list")
    assert said.splitlines()[-2:] == ["tests/test_sums.py::test_half", "tests/test_sums.py::test_twice"]

    small.sums.write_text(SUMS)
    code, said = small.command()
    assert code == 0 and "1 passed" in said                         # as before the mistake: only what failed is run again, said
    assert "nothing has changed" in small.command()[1]


def test_lines_that_no_test_runs(small):
    small.sums.write_text(SUMS.replace("    return x / 2", "    if x > 100:\n        return 50\n    return x / 2"))
    code, said = small.command()
    assert code == 0 and "No test runs src/hz441/sums.py: 10\n" in said, said


def test_since_the_last_commit(small):
    small.sums.write_text(SUMS.replace("x / 2", "x * 0.5"))
    assert small.command()[0] == 0
    assert "nothing has changed" in small.command()[1]
    code, said = small.command("--commit")
    assert code == 0 and "1 passed" in said, said


@needs_ty
def test_what_the_linters_say(small):
    small.sums.write_text(SUMS.replace("x / 2", "x.shape / 2 + len(3)").replace("FACTOR = 2", "import os\nFACTOR = 2"))
    code, said = small.command("--list")
    assert code == 1 and "sums.py:1:8: F401" in said and "ty: src/hz441/sums.py:10: " in said and said.count("ty: ") == 1, said


def test_a_program_that_cannot_be_read(small):
    small.sums.write_text(SUMS.replace("def half(x):", "def half(x:"))
    code, said = small.command()
    assert code == 1 and "sums.py:8" in said and "Traceback" not in said, said


def test_before_the_first_full_run(small):
    (small.sums.parents[2] / ".pytest_cache/441hz/touched.json").unlink()
    code, said = small.command()
    assert code == 2 and "run all of them once" in said, said


def test_conftest_concerns_every_test(small):
    file = small.tests.with_name("conftest.py")
    file.write_text(file.read_text() + "MORE = 1\n")
    code, said = small.command()
    assert code == 2 and "run them all" in said, said


def test_ty_is_not_installed(monkeypatch):
    def missing(name):
        raise changed.PackageNotFoundError(name)

    monkeypatch.setattr(changed, "version", missing)
    assert changed.new_reports({}) is None

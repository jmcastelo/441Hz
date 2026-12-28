"""Test what has changed: `.venv/bin/python tests/changed.py`

Ruff, what ty reports beyond the last commit, the tests that failed last, and those most to the point for what has changed since all
was well (`choose.py`). Then it says which of the changed lines no test runs. It takes seconds, and does not take the place of the
full run before a commit (`.venv/bin/python -m pytest`), which also renews what it knows (`touched.py`).
"""

from __future__ import annotations

import argparse
import collections
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import choose
from touched import FOLDER, RECORD, ROOT, Lines, Standing, base, read, texts, write

PYTHON = [sys.executable, "-m"]
TOGETHER = 12           # seconds of tests that one process runs; beyond, several do
START = 1.5             # seconds that a process needs before its first test
MOST = 14


def git(*what: str) -> bytes:
    return subprocess.run(["git", *what], cwd=ROOT, capture_output=True, check=True).stdout


def committed() -> dict[str, str]:
    """{file: its text} of the program and the tests at the last commit."""
    with tarfile.open(fileobj=io.BytesIO(git("archive", "HEAD", "src", "tests"))) as tar:
        return {m.name: tar.extractfile(m).read().decode() for m in tar if m.name.endswith(".py")}


# --- ty ---------------------------------------------------------------------------------------------

_REPORT = re.compile(r"(src/[^:]+):(\d+):\d+: (.*)")


def reports(folder: Path) -> list[tuple[str, int, str]]:
    """(file, line, what) for each report on the program in this folder."""
    r = subprocess.run([*PYTHON, "ty", "check", "--python", str(ROOT / ".venv"), "--output-format", "concise", "src"], cwd=folder,
                       capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"NO_COLOR": "1"})
    if r.returncode not in (0, 1):
        raise RuntimeError(r.stderr.strip()[-500:])
    return [(m[1], int(m[2]), m[3]) for m in map(_REPORT.match, r.stdout.splitlines()) if m]


def beyond(before: list, now: list) -> list[tuple[str, int, str]]:
    """The reports of now that were not there before. Lines move: the same words on the same file are the same report."""
    known = collections.Counter((file, what) for file, _, what in before)
    out = []
    for file, line, what in now:
        if known[file, what]:
            known[file, what] -= 1
        else:
            out.append((file, line, what))
    return out


def new_reports(before: dict[str, str]) -> list[tuple[str, int, str]] | None:
    """None: ty is not installed. Those of the last commit are kept until the next one."""
    try:
        state = f"{git('rev-parse', 'HEAD').decode().strip()} {version('ty')}"
    except PackageNotFoundError:
        return None
    kept = read(FOLDER / "ty.json")
    if kept.get("state") != state:
        with tempfile.TemporaryDirectory(prefix="441hz-ty-") as folder:
            (Path(folder) / "pyproject.toml").write_bytes(git("show", "HEAD:pyproject.toml"))      # (says for which Python)
            for file, text in before.items():
                if file.startswith("src/"):
                    (Path(folder) / file).parent.mkdir(parents=True, exist_ok=True)
                    (Path(folder) / file).write_text(text)
            kept = {"state": state, "reports": reports(Path(folder))}
        write(FOLDER / "ty.json", kept)
    return beyond(kept["reports"], reports(ROOT))


# --- the tests ----------------------------------------------------------------------------------------

def in_order(choice: choose.Choice, failed: list[str]) -> list[str]:
    """What to give to pytest: those that failed first. Tests in files that run whole are not named again."""
    named = [t for t in choice.tests if t.split("::")[0] not in choice.files and t not in failed and base(t) not in failed]
    return [*failed, *named, *sorted(choice.files)]


def lasts(what: list[str], seconds: dict[str, float]) -> float:
    """How long these tests took the last time, one after the other."""
    return sum(s for t, s in seconds.items() if any(t == w or t.startswith((f"{w}[", f"{w}::")) for w in what))


def main() -> int:
    parser = argparse.ArgumentParser(description="Test what has changed since all was well.")
    parser.add_argument("--commit", action="store_true", help="what has changed since the last commit")
    parser.add_argument("--list", action="store_true", help="only say which tests")
    parser.add_argument("--all-failures", action="store_true", help="go on after a failure")
    options = parser.parse_args()

    now, before = texts(), committed()
    ruff = subprocess.run([*PYTHON, "ruff", "check", "-q", "--output-format", "concise", "src", "tests"], cwd=ROOT).returncode
    found = new_reports(before)
    if found is None:
        print("ty is not installed: names and types are not checked.")
    for file, line, what in found or []:
        print(f"ty: {file}:{line}: {what}")

    lines, standing = Lines.load(), Standing.load()
    if not lines.lines:
        print("Nothing is known yet of what each test runs: run all of them once (.venv/bin/python -m pytest).")
        return 2
    then = before if options.commit or not standing.texts else standing.texts
    chooser = choose.Chooser(lines, then, now)
    try:
        choice = chooser.choose()
    except SyntaxError:                         # (Ruff has said where)
        return ruff or 2
    if choice.everything:
        print(f"{choice.everything} concerns every test: run them all (.venv/bin/python -m pytest).")
        return 2
    what = in_order(choice, sorted(chooser.existing(standing.failed)))
    changed = [f for f in sorted(then.keys() | now.keys()) if then.get(f) != now.get(f)]
    if not what:
        print("Nothing to test:", "nothing has changed." if not changed else f"no test runs what has changed in {', '.join(changed)}.")
        return ruff
    long = lasts(what, lines.seconds)
    workers = 0 if long < TOGETHER else min(MOST, max(2, round(long / 4)))
    print(f"Files changed: {len(changed)}. Tests, or whole files of them: {len(what)}, about {START + long / max(1, workers):.0f} s"
          f"{f' with {workers} processes' if workers else ''}.", flush=True)
    if options.list:
        print(*what, sep="\n")
        return ruff

    (FOLDER / "last.json").unlink(missing_ok=True)
    code = subprocess.run([*PYTHON, "pytest", "-q", "-n", str(workers), *([] if options.all_failures else ["-x"]), *what], cwd=ROOT,
                          env={"HZ441_TEST_TIMEOUT": "30"} | os.environ | {RECORD: "1"}).returncode      # (a test that hangs ends sooner)
    last = read(FOLDER / "last.json")
    standing = Standing(standing.texts, chooser.existing(standing.failed))
    standing.after(last.get("ran", []), last.get("failed", []), now, done=code == 0).save()
    if code == 0:                               # (otherwise some have not had their turn)
        for file, numbers in choose.not_run(Lines.load(), then, now).items():
            print(f"No test runs {file}: {choose.ranges(numbers)}")
    return code or ruff


if __name__ == "__main__":
    sys.exit(main())

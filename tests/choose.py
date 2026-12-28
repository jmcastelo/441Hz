"""Which tests to run for a change of the program or of the tests.

For each statement that has changed, the `EACH` tests most to the point among those that ran it: the ones that run little else, and
are quick. New statements take the tests of the lines beside them. Of what the recorder does not see run (`touched.py`: constants,
signatures, code compiled by Numba, work in other processes) it takes the tests of the lines that mention it, and for functions also
the whole test file of that area. Changed tests run themselves.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import cache
from pathlib import PurePath

from touched import PROGRAM, Lines, base

# Tests for each statement. Of 88 random planted mistakes that at least one test notices, the first 3 notice 74 (in 1.2 s), 5 78 (in 2.5 s),
# 12 81 (in 4.6 s) and 20 86 (in 6.6 s).
EACH = 5
UNSEEN = 25             # and at most, for one that is only mentioned
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass
class Choice:
    tests: list[str] = field(default_factory=list)          # the most to the point first
    files: set[str] = field(default_factory=set)            # whole test files
    everything: str = ""                                    # the file for which all the tests should run


@dataclass(frozen=True)
class Statement:
    node: ast.stmt
    first: int                                              # its own lines: of a compound statement only the head
    last: int
    within: tuple[ast.stmt, ...]                            # the classes and functions around it, the outermost first

    @property
    def function(self):
        return next((n for n in reversed(self.within) if isinstance(n, FUNCTION)), None)

    @property
    def names(self) -> set[str]:
        """What it defines, for statements outside functions."""
        if hasattr(self.node, "name"):
            return {self.node.name}
        return {n.id for n in ast.walk(self.node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


@cache
def statements(text: str) -> tuple[Statement, ...]:
    out = []

    def go(node, within):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, ast.stmt):
                inner = [c.lineno for c in ast.walk(n) if isinstance(c, ast.stmt) and c is not n]
                first = min([n.lineno, *(d.lineno for d in getattr(n, "decorator_list", []))])
                out.append(Statement(n, first, max(first, min(inner) - 1) if inner else n.end_lineno, within))
                go(n, (*within, n) if isinstance(n, (*FUNCTION, ast.ClassDef)) else within)
            else:                                           # (the handlers of a `try`, the cases of a `match`)
                go(n, within)

    go(ast.parse(text), ())
    return tuple(out)


def at(text: str, numbers: Iterable[int]) -> list[Statement]:
    """The statements that have one of these lines."""
    numbers = set(numbers)
    return [s for s in statements(text) if not numbers.isdisjoint(range(s.first, s.last + 1))]


def _plain(line: str) -> bool:
    """A line that does nothing."""
    return not line.strip() or line.lstrip().startswith("#")


@cache
def changes(old: str, new: str) -> tuple[frozenset[int], frozenset[int]]:
    """The lines of the old text that are gone or changed, and those of the new one that are new or changed; not empty ones or remarks."""
    a, b = old.split("\n"), new.split("\n")
    gone, come = set(), set()
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            gone |= {i + 1 for i in range(i1, i2) if not _plain(a[i])}
            come |= {j + 1 for j in range(j1, j2) if not _plain(b[j])}
    return frozenset(gone), frozenset(come)


def _word(name: str) -> re.Pattern:
    return re.compile(rf"\b{name}\b")


def _remark(s: Statement) -> bool:
    return isinstance(s.node, ast.Expr) and isinstance(s.node.value, ast.Constant)


def _compiled(function) -> bool:
    return any("jit" in ast.unparse(d) for d in function.decorator_list)


@cache
def _named(text: str) -> dict[str, set[int]]:
    """{name: the lines that use it}"""
    out: dict[str, set[int]] = {}
    for n in ast.walk(ast.parse(text)):
        name = getattr(n, "id", None) or getattr(n, "attr", None) or (n.arg if isinstance(n, (ast.arg, ast.keyword)) else None)
        if name:
            out.setdefault(name, set()).add(n.lineno)
    return out


def _mentions(text: str, names: Iterable[str]) -> set[int]:
    return set().union(*(_named(text).get(n, ()) for n in names))


def _nearest(lines: Lines, file: str, s: Statement) -> set[str]:
    """The tests of the nearest lines before and after a new statement, in the same function."""
    f = s.function
    before = (range(n, n + 1) for n in range(s.first - 1, f.lineno, -1))
    after = (range(n, n + 1) for n in range(s.last + 1, f.end_lineno + 1))
    return set().union(*(next((t for r in side if (t := lines.tests_of(file, r))), set()) for side in (before, after)))


class Chooser:
    """`then` is the program as it was when all was well, `now` as it is. `each`: tests for each statement."""

    def __init__(self, lines: Lines, then: dict[str, str], now: dict[str, str], each: int = EACH):
        self.each = each
        self.old, self.new, self.then, self.now = lines.brought_to(then), lines.brought_to(now), then, now
        self.recorded = lines.texts
        self.choice = Choice()
        self._tests: set[str] = set()

    def choose(self) -> Choice:
        for file in sorted(self.then.keys() | self.now.keys()):
            old, new = self.then.get(file, ""), self.now.get(file, "")
            if old == new:
                continue
            if file.startswith(PROGRAM):
                self._program(file, old, new)
            elif PurePath(file).name.startswith("test_"):
                self._test_file(file, old, new)
            elif PurePath(file).name == "conftest.py":
                self.choice.everything = file
            elif file.startswith("tests/"):
                self._helper(file, old, new)
        self.choice.tests = sorted(self.existing(self._tests), key=self.new.weight)
        return self.choice

    # --- the program ---

    def _program(self, file, old, new):
        gone, come = changes(old, new)
        for s in at(old, gone):
            if not _remark(s):
                self._take(self.old.tests_of(file, range(s.first, s.last + 1)))
                if not s.function or isinstance(s.node, FUNCTION):
                    self._mentioned(s.names, file)
        for s in at(new, come):
            if _remark(s):
                continue
            if not s.function or isinstance(s.node, FUNCTION):
                self._mentioned(s.names, file)
                if isinstance(s.node, FUNCTION):
                    self._take(self._of_function(self.new, file, s.node))
            elif _compiled(s.function) or not self._of_function(self.new, file, s.function):
                self._mentioned({s.function.name}, file)            # nothing is seen of it
                self._area(file)
            elif not self.new.tests_of(file, range(s.first, s.last + 1)):
                self._take(_nearest(self.new, file, s))

    def _take(self, tests, most=0):
        self._tests |= set(sorted(tests, key=self.new.weight)[:most or self.each])

    @staticmethod
    def _of_function(lines, file, f):
        return lines.tests_of(file, range(f.lineno, f.end_lineno + 1))

    def _mentioned(self, names, home):
        """The tests of the lines that mention these names, and of those that mention what is made of them where nothing is seen to run."""
        todo, known, got = set(names), set(names), set()
        module = _word(PurePath(home).stem)                 # (names like `size` are used everywhere: first where its file is)
        near = {f for f, text in self.now.items() if f.startswith(PROGRAM) and (f == home or module.search(text))}
        while todo:
            found = set()
            for file, text in self.now.items():
                if file not in near or not any(n in text for n in todo):
                    continue
                for s in at(text, _mentions(text, todo)):
                    tests = self.new.tests_of(file, range(s.first, s.last + 1))
                    if s.function and not isinstance(s.node, FUNCTION):
                        got |= set(sorted(tests, key=self.new.weight)[:self.each])
                        if not self._of_function(self.new, file, s.function):
                            found.add(s.function.name)
                    elif not hasattr(s.node, "name"):
                        found |= s.names
            todo = {n for n in found - known if not n.startswith("__")}
            known |= todo
        if got:
            self._take(got, max(UNSEEN, self.each))
        else:
            self._area(home)

    def _area(self, file):
        """The test file with the name of a file of the program, or else the one whose tests run the most of it."""
        own = f"tests/test_{PurePath(file).stem.strip('_')}.py"
        if own in self.now:
            self.choice.files.add(own)
            return
        much: dict[str, int] = {}
        for test, ran in self.new.lines.get(file, {}).items():
            much[test.split("::")[0]] = much.get(test.split("::")[0], 0) + len(ran)
        if much:
            self.choice.files.add(max(much, key=much.get))

    # --- the tests ---

    def _test_file(self, file, old, new):
        if not new:
            return
        _, come = changes(old, new)
        gone = changes(old, new)[0]
        lost = {n for s in at(old, gone) for n in ([s.within[-1].name] if s.within else s.names)}
        self._users(file, new, [s for s in at(new, come) if not _remark(s)], lost)

    def _helper(self, file, old, new):
        gone, come = changes(old, new)
        names = {n for text, numbers in ((old, gone), (new, come)) for s in at(text, numbers) if not _remark(s)
                 for n in ([s.within[0].name] if s.within else s.names)}
        todo = names
        while todo:                             # what is made with them in the same file
            todo = {n for s in at(new, _mentions(new, todo)) for n in ([s.within[0].name] if s.within else s.names)} - names
            names |= todo
        module = _word(PurePath(file).stem)
        for other, text in self.now.items():
            if other != file and other.startswith("tests/") and module.search(text) and set(_mentions(text, names)):
                if PurePath(other).name.startswith("test_"):
                    self._users(other, text, [], names)
                elif PurePath(other).name == "conftest.py":
                    self.choice.everything = file

    def _users(self, file, text, changed, names):
        """The tests of a file that hold a changed statement, or that use one of these names, also through others."""
        got, known = set(), set()

        def tell(s):
            around = (*s.within, s.node) if hasattr(s.node, "name") else s.within
            for k, n in enumerate(around):
                if isinstance(n, FUNCTION) and n.name.startswith("test"):
                    got.add("::".join([file, *(m.name for m in around[:k + 1])]))
                    return set()
            if around and isinstance(around[0], ast.ClassDef) and around[0].name.startswith("Test") and not isinstance(around[-1], FUNCTION):
                got.add(f"{file}::{around[0].name}")            # (what the tests of a class share)
            return {n.name for n in around} or s.names

        todo = set(names).union(*(tell(s) for s in changed))
        while todo:
            known |= todo
            todo = set().union(*(tell(s) for s in at(text, _mentions(text, todo)))) - known
        self._tests |= got

    def existing(self, tests):
        """Those that are still there. All the examples of a test whose file has changed: they may have other names."""
        there = {file: {"::".join([file, *(n.name for n in s.within), s.node.name]) for s in statements(text) if hasattr(s.node, "name")}
                 for file, text in self.now.items() if PurePath(file).name.startswith("test_")}
        out = set()
        for t in tests:
            file = t.split("::")[0]
            if base(t) in there.get(file, ()):
                out.add(t if self.now[file] == self.recorded.get(file) else base(t))
        return {t for t in out if t == base(t) or base(t) not in out}


# --- what no test runs ---------------------------------------------------------------------------

def runnable(text: str) -> set[int]:
    """The lines within functions that Python tells the recorder of when they run."""
    out = set()

    def go(code):
        for c in code.co_consts:
            if hasattr(c, "co_code"):
                go(c)
        if code.co_flags & 1 and code.co_name not in ("__annotate__", "<lambda>"):         # (a function, not the body of a class)
            out.update({n for *_, n in code.co_lines() if n} - {code.co_firstlineno})

    go(compile(text, "", "exec"))
    for s in statements(text):
        if s.function and _compiled(s.function) or isinstance(s.node, FUNCTION):
            out.difference_update(range(s.first, s.last + 1))
    return out


def not_run(lines: Lines, then: dict[str, str], now: dict[str, str]) -> dict[str, list[int]]:
    """{file: its new or changed lines that no test runs}, as far as the recorder sees."""
    out = {}
    lines = lines.brought_to(now)
    for file, text in now.items():
        if file.startswith(PROGRAM) and text != then.get(file, ""):
            ran = {n for numbers in lines.lines.get(file, {}).values() for n in numbers}
            if missing := sorted((changes(then.get(file, ""), text)[1] & runnable(text)) - ran):
                out[file] = missing
    return out


def ranges(numbers: list[int]) -> str:
    """12, 14–17"""
    out: list[list[int]] = []
    for n in numbers:
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(f"{a}" if a == b else f"{a}–{b}" for a, b in out)


"""Small mistakes to plant in the program, to see whether the tests notice (`plant.py`).

Made by themselves, one at each place where one fits: `<` for `<=`, `+` for `-`, a number that is one too large, a condition that is
always met, a call left out, a value not returned. Or written by hand, as (file, old text, new text). A mistake changes one place in the
text of a file, so that all the lines keep their numbers.
"""

from __future__ import annotations

import ast
import random
import runpy
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

COMPARISONS = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">"), ast.Eq: ("==", "!="),
               ast.NotEq: ("!=", "=="), ast.In: ("in", "not in"), ast.NotIn: ("not in", "in"), ast.Is: ("is", "is not"),
               ast.IsNot: ("is not", "is")}
OPERATORS = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.Mult: ("*", "/"), ast.Div: ("/", "*"), ast.FloorDiv: ("//", "*"),
             ast.Mod: ("%", "*")}
WORDS = ("setToolTip", "setStatusTip", "setWhatsThis")        # calls that only explain: no test need notice that one is gone


@dataclass(frozen=True)
class Mistake:
    file: str
    text: str                       # of the whole file, without the mistake
    start: int                      # the place in it, from `start` to `end`
    end: int
    new: str                        # what stands there instead

    @cached_property
    def planted(self) -> str:
        return self.text[:self.start] + self.new + self.text[self.end:]

    @property
    def line(self) -> int:
        return self.text.count("\n", 0, self.start) + 1

    @property
    def is_number(self) -> bool:
        return self.text[self.start:self.end][:1].isdigit()

    def __str__(self) -> str:
        def short(s):
            s = " ".join(s.split())
            return s if len(s) < 50 else s[:47] + "..."

        around = self.text.split("\n")[self.line - 1].strip()
        return f"{self.file}:{self.line}: {short(self.text[self.start:self.end]) or 'nothing'} → {short(self.new) or 'nothing'}   in: {short(around)}"


class _Places:
    """Turns the places of the syntax tree (line, byte in the line) into places in the text."""

    def __init__(self, text: str):
        self.text, self.starts = text, [0]
        self.lines = text.split("\n")
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line) + 1)

    def at(self, line: int, byte: int) -> int:
        return self.starts[line - 1] + len(self.lines[line - 1].encode()[:byte].decode())

    def start(self, n) -> int:
        return self.at(n.lineno, n.col_offset)

    def end(self, n) -> int:
        return self.at(n.end_lineno, n.end_col_offset)


def all_of(file: str, text: str) -> list[Mistake]:
    """Every mistake that can be made by itself in the functions, methods and constants of a file. (`some_of` leaves out those with
    which it would be no Python any more.)"""
    places = _Places(text)
    out = []

    def whole(n, new):
        out.append(Mistake(file, text, places.start(n), places.end(n), new))

    def between(a, b, old, new):
        k = text.find(old, places.end(a), places.start(b))
        if k >= 0:
            out.append(Mistake(file, text, k, k + len(old), new))

    def go(n):
        for change in _changes(n):
            (between if len(change) == 4 else whole)(*change)
        if isinstance(n, ast.JoinedStr):                    # (texts are left alone)
            return
        for child in ast.iter_child_nodes(n):
            if child is not getattr(n, "annotation", None) and child is not getattr(n, "returns", None):
                go(child)

    go(ast.parse(text))
    return list(dict.fromkeys(out))


def some_of(could: list[Mistake], n: int, seed: int) -> list[Mistake]:
    """`n` of them at random, in the order of the text."""
    could = random.Random(seed).sample(could, len(could))
    out = []
    for m in could:
        if len(out) == n:
            break
        if _reads(m.planted):
            out.append(m)
    return sorted(out, key=lambda m: (m.file, m.start, m.new))


def _changes(n) -> Iterator[tuple]:
    """(what, instead), or (left, right, what stands between them, instead)"""
    match n:
        case ast.Compare(left=left, ops=[op], comparators=[right]) if type(op) in COMPARISONS:
            yield left, right, *COMPARISONS[type(op)]
        case ast.BinOp(left=left, op=op, right=right) if type(op) in OPERATORS and not _is_text(left) and not _is_text(right):
            yield left, right, *OPERATORS[type(op)]
        case ast.BoolOp(op=op, values=[left, right, *_]):
            yield left, right, *(("and", "or") if isinstance(op, ast.And) else ("or", "and"))
        case ast.UnaryOp(op=ast.Not(), operand=what):
            yield n, f"bool({ast.unparse(what)})"
        case ast.Constant(value=bool(value)):
            yield n, str(not value)
        case ast.Constant(value=int(value)):
            yield n, str(value + 1)
        case ast.Constant(value=float(value)):
            yield n, repr(value * 1.5 if value else 1.0)
        case ast.If(test=test) | ast.IfExp(test=test):
            yield test, "True"
            yield test, "False"
        case ast.Expr(value=ast.Call(func=f)) if getattr(f, "attr", "") not in WORDS:
            yield n, "pass"
        case ast.Return(value=value) if value is not None and not (isinstance(value, ast.Constant) and value.value is None):
            yield n, "return None"


def _is_text(n) -> bool:
    return isinstance(n, ast.JoinedStr) or isinstance(n, ast.Constant) and isinstance(n.value, str)


def _reads(text: str) -> bool:
    try:
        ast.parse(text)
    except SyntaxError:
        return False
    return True


def on_lines(mistakes: list[Mistake], numbers: Collection[int]) -> list[Mistake]:
    return [m for m in mistakes if m.line in numbers]


def by_hand(path: Path, texts: dict[str, str]) -> list[Mistake]:
    """Those of a Python file with a list `MISTAKES` of (file, old text, new text); the old text must stand once in the file."""
    out = []
    for file, old, new in runpy.run_path(str(path))["MISTAKES"]:
        times = texts[file].count(old) if file in texts else 0
        if times != 1:
            raise ValueError(f"{file}: {old!r} stands {times} times in it, not once")
        start = texts[file].index(old)
        out.append(Mistake(file, texts[file], start, start + len(old), new))
        if not _reads(out[-1].planted):
            raise ValueError(f"{file}: with {new!r} it is no Python any more")
    return out

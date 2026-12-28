"""Mistakes made to be planted (`mistakes.py`)."""

import pytest

from mistakes import Mistake, all_of, by_hand, on_lines, some_of


def made(line):
    """The line with each of its mistakes."""
    return [m.planted for m in all_of("f.py", line)]


@pytest.mark.parametrize("line, planted", [
    ("a < b", ["a <= b"]),
    ("a is not b", ["a is b"]),
    ("(a) in (b)", ["(a) not in (b)"]),                                                     # brackets around stay
    ("a // b", ["a * b"]),
    ("a - -b", ["a + -b"]),                                                                 # the first of two signs
    ("'x' + b", []),                                                                        # texts are left alone
    ("f'{a + 1}'", []),
    ("a and b", ["a or b"]),
    ("not a", ["bool(a)"]),
    ("x = False", ["x = True"]),
    ("x = 3", ["x = 4"]),
    ("x = 2.0", ["x = 3.0"]),
    ("x = 0.0", ["x = 1.0"]),
    ("a if b else c", ["a if True else c", "a if False else c"]),
    ("if a:\n    b", ["if True:\n    b", "if False:\n    b"]),
    ("f(a)", ["pass"]),
    ("x.setToolTip(a)", []),
    ("def f():\n    return a", ["def f():\n    return None"]),
    ("def f():\n    return None", []),
    ("def f():\n    return", []),
    ("def f(a: X[1] = 2) -> Y[3]: g", ["def f(a: X[1] = 3) -> Y[3]: g"]),                   # not in what only says a type
    ("ééé = 'ñ', a < b", ["ééé = 'ñ', a <= b"]),                                            # letters longer than a byte
    ("a < b < c", []),
])
def test_what_is_made(line, planted):
    assert made(line) == planted


def test_the_rest_stays():
    text = "a = 1\n\n\ndef f(x):\n    # < in a remark\n    if x < 2:\n        g(x)\n"
    found = all_of("f.py", text)
    assert [m.line for m in found] == [1, 6, 6, 6, 6, 7]
    assert all(m.planted.count("\n") == text.count("\n") for m in found)
    assert [m.new for m in on_lines(found, {7, 1})] == ["2", "pass"]
    assert [m.is_number for m in found] == [True, False, False, False, True, False]
    assert str(found[-1]) == "f.py:7: g(x) → pass   in: g(x)"


def test_some_of_them():
    could = [Mistake("f.py", f"x = {n}", 4, 5, "= y" if n % 2 else "y") for n in range(10)]     # every other one is no Python
    got = [m.text for m in some_of(could, 3, seed=1)]
    assert len(got) == 3 and set(got) <= {f"x = {n}" for n in range(0, 10, 2)}
    assert got == [m.text for m in some_of(could, 3, seed=1)] and len({tuple(m.text for m in some_of(could, 3, s)) for s in range(9)}) > 1
    assert len(some_of(could, 100, seed=1)) == 5


class TestByHand:
    @pytest.fixture
    def read(self, tmp_path):
        def read(*mistakes):
            (tmp_path / "m.py").write_text(f"MISTAKES = {list(mistakes)!r}")
            return by_hand(tmp_path / "m.py", {"f.py": "a = b\nc = b\n"})

        return read

    def test_read(self, read):
        assert [(m.planted, m.line) for m in read(("f.py", "c = b", "c = d"), ("f.py", "a = ", ""))] == [("a = b\nc = d\n", 2), ("b\nc = b\n", 1)]

    @pytest.mark.parametrize("mistake, why", [
        (("f.py", "= b", "= d"), "stands 2 times"), (("f.py", "x", "y"), "stands 0 times"), (("g.py", "a", "b"), "stands 0 times"),
        (("f.py", "a = b", "a = = b"), "no Python"),
    ])
    def test_one_that_does_not_fit(self, read, mistake, why):
        with pytest.raises(ValueError, match=why):
            read(mistake)

"""The examples of the tests that state a rule (`rules.py`)."""

import os
import subprocess
import sys

import hypothesis.strategies as st
import pytest
from hypothesis import given

import rules


def examples_of() -> list[int]:
    """Those that a rule about numbers is tried on in a short run."""
    seen = []

    @rules.settings(200)
    @given(st.integers(0, 10**12))
    def rule(n):
        seen.append(n)

    rule()
    return seen


@pytest.mark.skipif(rules.PARTS > 0, reason="a long run has new ones")
def test_the_same_in_every_run(tmp_path, monkeypatch):
    """Whatever else is loaded: by itself, Hypothesis also tries the numbers that it finds in the program."""
    before = examples_of()
    (tmp_path / "numbers_for_a_rule.py").write_text("A = [" + ", ".join(str(700_000_000 + 7 * i) for i in range(100)) + "]")
    monkeypatch.syspath_prepend(tmp_path)
    __import__("numbers_for_a_rule")
    try:
        assert len(before) >= 100 and examples_of() == before
    finally:
        del sys.modules["numbers_for_a_rule"]


@pytest.mark.slow("collects tests in a process of its own")
def test_a_long_run_is_cut_into_parts():
    def collected(parts: str) -> list[str]:
        out = subprocess.run([sys.executable, "-m", "pytest", "-n", "0", "--collect-only", "-q", "-m", "rule", "tests/test_tick_rules.py"],
                             env=os.environ | {"HZ441_RULES": parts}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=50,
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout
        return [line.split("::")[1] for line in out.splitlines() if "::" in line]

    names = ["test_any_clicks", "test_clicks_taken_back"]
    assert collected("") == names and collected("3") == [f"{name}[{i}]" for name in names for i in range(3)]

"""Tests that state a rule, tried on examples that Hypothesis makes up (`test_*_rules.py`).

In every run each rule has the same few examples, so that a test never fails for what nobody changed. With `HZ441_RULES=5` each has
50 times as many, new ones each time, in 5 parts that run at the same time; that is done every week on GitHub, and by hand after a
change in what they are about:

    HZ441_RULES=10 .venv/bin/python -m pytest -m rule

What such a run finds is to be written down as a test of its own, as the few examples of every run would most likely miss it.
"""

import os

import hypothesis
import pytest
from hypothesis import HealthCheck, Phase
from hypothesis.internal.conjecture import providers

from kept import FOLDER

PARTS = int(os.environ.get("HZ441_RULES") or 0)         # of a long run; 0: a short one
MORE = 10                                               # examples in each part of it, for one in a short run

os.environ.setdefault("HYPOTHESIS_STORAGE_DIRECTORY", str(FOLDER / "hypothesis"))       # (or it makes a folder of its own here)
# It would also try the numbers and words in the source of all that is loaded: then the examples would depend on the tests before.
providers._get_local_constants = providers.Constants


def settings(examples: int, **more) -> hypothesis.settings:
    phases = [Phase.explicit, Phase.generate]
    if not os.environ.get("HZ441_PLANTED"):             # (`plant.py` only wants to know whether it fails)
        phases.append(Phase.shrink)                     # look for the simplest example that fails
    return hypothesis.settings(max_examples=examples * (MORE if PARTS else 1), derandomize=not PARTS, database=None, deadline=None,
                               phases=phases, suppress_health_check=list(HealthCheck), **more)


def tried(examples: int):
    """For a test with `@given`: how many examples it has in a short run."""
    return lambda test: pytest.mark.rule(settings(examples)(test))

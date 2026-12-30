"""What holds for any chords and any sections that a mixed walk is asked for (`hz441.wished_chords`, `gui.wish_rows`, M57)."""

from functools import lru_cache

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from rules import tried

from hz441.parts_walk import BAR, PartsWalk
from hz441.sections import times
from hz441.wishes import Mark, Row, Wishes
from test_mixer import app  # noqa: F401 - fixture
from test_parts_walk import material
from test_wished_chords import FIXED

LENGTH, BEAT = 160, 0.5                     # s: marks stand on bars, of two seconds
TEXTS = ["C", "C F", "C G Am", "Dm | C F | G", "Am E - F G", "C G Am F Dm Em G"]


@st.composite
def songs(draw):
    """Sections, and a row of chords; no two marks of a row at one moment."""
    def moments(least):
        return [2.0 * at for at in sorted(draw(st.sets(st.integers(0, LENGTH // 2 - 1), min_size=least, max_size=6)))]
    form = tuple(Mark(at, draw(st.sampled_from([*"ABAB", None]))) for at in moments(1))
    chords = tuple(Mark(at, draw(st.sampled_from([*TEXTS, None])), here=draw(st.booleans())) for at in moments(1))
    return Wishes((Row("section", form), Row("chords", chords)), LENGTH, back=draw(st.sampled_from(["same", "new"])))


@lru_cache(1)
def tunes():
    return material()


def asked(wishes) -> tuple:
    """The walk's guide, and beat by beat what its harmony is asked for, as it is written; −1 where it is free."""
    guide = PartsWalk(tunes(), 0, FIXED.__class__(**{**FIXED.__dict__, "mix_beat": BEAT}), seconds=LENGTH, wishes=wishes).guide
    bars = [guide.chords._written(beat, BAR) for beat in range(0, int(LENGTH / BEAT), BAR)]
    return guide, np.concatenate([np.full(BAR, -1) if bar is None else bar for bar in bars])


@tried(40)
@given(wishes=songs())
def test_the_strip_shows_what_the_harmony_is_asked_for(app, wishes):  # noqa: F811
    """On each beat, wherever the marks and the sections are."""
    from hz441.gui.wish_rows import WishRows

    rows = drawn(app)
    rows.show_wishes(wishes)
    row, shown = rows.out.wishes.row("chords"), np.full(int(LENGTH / BEAT), -1)
    for k, mark in enumerate(row.marks):
        end = row.marks[k + 1].at if k + 1 < len(row.marks) else LENGTH
        for a, b, chord in WishRows.cells(rows, row, k, end) if mark.value is not None else ():
            shown[round(a / BEAT):round(b / BEAT)] = chord
    assert shown.tolist() == asked(wishes)[1].tolist()


@lru_cache(1)
def drawn(_app):
    """A strip without a walk."""
    from hz441.gui.part_lanes import PartLanes

    lanes = PartLanes(str, lambda tid: None)
    lanes.wishes.set_length(LENGTH)
    drawn.lanes = lanes
    return lanes.wishes.rows


@tried(40)
@given(wishes=songs())
def test_a_return_has_the_chords_of_the_first_time(wishes):
    """Bar by bar, where no mark is for one section only, nor stands in a return."""
    chords, form = wishes.row("chords"), PartsWalk(tunes(), 0, FIXED, wishes=wishes).guide.unfolded.sections
    kept = tuple(Mark(m.at, m.value) for m in chords.marks if not any(one.first and one.start <= m.at < one.end for one in form))
    guide, chord = asked(wishes.put(Row("chords", kept)))
    for one in guide.unfolded.sections:
        for t in times(one):
            for at in np.arange(0, min(one.first.end - one.first.start, one.end - t), BEAT):
                assert chord[int((t + at) / BEAT)] == chord[int((one.first.start + at) / BEAT)]

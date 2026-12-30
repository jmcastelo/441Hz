"""What holds for any song that is written as marks (`hz441.like_song`): read again, returns written out, they say what each of its blocks does."""

from itertools import groupby

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from rules import tried

from hz441.like_song import BLOCK, LOUD_STEP, _sections, _Writer, as_wishes, outline
from hz441.sections import unfolded
from hz441.wishes import Row, Wishes
from hz441.written_chords import BAR
from test_song_rounds import playing

CHORDS = ("C F", "Am G", "Dm Em F G", "C")


@st.composite
def songs(draw, unsteady=True):
    """A song of some sections, each of one to four blocks, a return maybe longer or shorter than the first time; its beats not all alike."""
    form = draw(st.lists(st.tuples(st.sampled_from("ABC"), st.integers(1, 4)), min_size=1, max_size=7))
    n = BLOCK * sum(blocks for _, blocks in form)
    texts = [draw(st.sampled_from(CHORDS)) for _ in form]
    m = playing((" ".join(_bars(text, 4 * blocks) for text, (_, blocks) in zip(texts, form)), 1, draw(st.integers(0, 11)))
                if n // BAR <= 64 else ("C", n // BAR, 0))
    if unsteady:
        beat = 0.5 * np.random.default_rng(draw(st.integers(0, 99))).normal(1, 0.004, n)
        m.times[:], m.durations[:] = np.concatenate([[0], np.cumsum(beat)[:-1]]), beat
        m.ends[:] = np.cumsum(beat)
    starts = np.cumsum([0, *(BLOCK * blocks for _, blocks in form)])
    return outline(m, 0, [(letter, int(a), BLOCK * blocks) for (letter, blocks), a in zip(form, starts)])


def runs(form):
    """(where it starts, the letter, itself as often as it stands there) of each section."""
    at = 0
    for letter, same in groupby(form):
        same = list(same)
        yield at, letter, same
        at += len(same)


def _bars(text, bars) -> str:
    chords = text.split()
    return " ".join(chords[k % len(chords)] for k in range(bars))


def said(o, wishes, what, lane=""):
    """What holds in the middle of each block."""
    row = unfolded(wishes).wishes.row(what, lane)
    for blocks in o.blocks:
        for start, beats in blocks:
            k = row.before(o.at(start + beats // 2)) if row else -1
            yield start, None if k < 0 else row.marks[k].value


@tried(60)
@given(songs(), st.data())
def test_numbers_are_said_as_near_as_was_meant(o, data):
    wanted = {row: data.draw(st.integers(-9, 6)) for blocks in o.blocks for row, _ in blocks}
    row = _Writer(o, True).row("loudness", "", lambda row, _: float(wanted[row]), LOUD_STEP, 0.0)
    assert [mark.at for mark in row.marks] == sorted({mark.at for mark in row.marks})
    for start, value in said(o, Wishes((_sections(o), row), o.seconds), "loudness"):
        assert abs((value or 0) - wanted[start]) <= LOUD_STEP


@tried(60)
@given(songs(), st.data())
def test_words_are_said_as_they_were_meant(o, data):
    wanted = {row: data.draw(st.sampled_from([None, "", "voice"])) for blocks in o.blocks for row, _ in blocks}
    row = _Writer(o, True).row("who", "voice", lambda row, _: wanted[row])
    assert dict(said(o, Wishes((_sections(o), row), o.seconds), "who", "voice")) == wanted


@tried(30)
@given(songs())
def test_no_more_is_written_than_without_returns(o):
    """And a song that does the same in each return has all of its marks in the first ones."""
    letters = {letter: k for k, letter in enumerate("ABC")}
    does = {row: float(-3 * letters[p.letter]) for p, blocks in zip(o.passages, o.blocks) for row, _ in blocks}
    row = _Writer(o, True).row("loudness", "", lambda row, _: does[row], LOUD_STEP, 0.0)
    firsts = [o.at(p.row) for k, p in enumerate(o.passages) if p.letter not in {q.letter for q in o.passages[:k]}]
    assert {mark.at for mark in row.marks} <= set(firsts)


@tried(40)
@given(songs())
def test_the_chords_of_a_song_are_those_that_are_asked_for(o):
    """Bar by bar, in the walk that goes by its marks and has its beats, as far as the marks are right (`written_right`)."""
    from hz441.like_song import written_right
    from hz441.parts_walk import PartsWalk
    from hz441.walk import WalkOptions
    w = PartsWalk(o.m, 0, WalkOptions(mix="patchwork", piece=8.0), None, None, as_wishes(o, ("section", "chords", "key"), ("bass",)))
    w.guide.reach(o.end)
    right = [int(w.guide.chords.at(beat, 1)[0].argmax()) == o.m.chord[beat] for beat in range(o.end - o.row)]
    assert np.mean(right) == pytest.approx(written_right(o), abs=BAR / len(right) + 1e-6) and len(right) == w.row + o.end


@pytest.mark.parametrize("form, starts, wanted", [
    ("AABAC", [0, 8.007, 16.005, 24.01, 32.017, 40.022], (2, 0, -3, 2, 0)),
    ("AABAAC", [0, 8, 16, 24, 32.005, 40.01, 48], (0, -3, 0, 0, -3, 0)),
], ids=["where its first time changed", "a hundredth later than its first time"])
def test_what_follows_a_return_that_ends(form, starts, wanted):
    """As it was in 12 of 64 000 such songs: whoever wrote the marks and whoever read them did not agree what still comes just then, and what
    followed the return was as loud as something else."""
    m, n = playing(("C", 4 * len(form), 0)), BLOCK * len(form)
    m.times[:] = np.interp(np.arange(n), np.arange(0, n + 1, BLOCK), starts)
    m.ends[:] = [*m.times[1:], starts[-1]]
    o = outline(m, 0, [(letter, k * BLOCK, len(same) * BLOCK) for k, letter, same in runs(form)])
    wanted = dict(zip(range(0, n, BLOCK), map(float, wanted)))
    row = _Writer(o, True).row("loudness", "", lambda row, _: wanted[row], LOUD_STEP, 0.0)
    assert {start: value or 0 for start, value in said(o, Wishes((_sections(o), row), o.seconds), "loudness")} == wanted


def test_a_row_of_nothing():
    m = playing(("C", 8, 0))
    o = outline(m, 0, [("A", 0, 32)])
    assert _Writer(o, True).row("loudness", "", lambda *_: 0.0, LOUD_STEP, 0.0) == Row("loudness", ())

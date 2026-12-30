"""What holds for any marks and any sections (`hz441.sections`)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from rules import tried

from hz441.sections import OFTEN, falls, sections, times, unfolded
from hz441.wishes import Mark, Row, Wishes

LENGTH = 200
moments = st.integers(0, LENGTH - 1).map(float)


@st.composite
def songs(draw):
    """Sections, and a row of loudness marks; no two marks of a row at one moment."""
    borders = sorted(draw(st.sets(st.integers(0, LENGTH // 5 - 1), min_size=1, max_size=8)))
    row = Row("section", tuple(Mark(5.0 * at, draw(st.sampled_from([*"ABC", None]))) for at in borders))
    marks = tuple(Mark(at, draw(st.sampled_from([-6, -3, 0, 3, None])), glide=draw(st.booleans()), here=draw(st.booleans()))
                  for at in sorted(draw(st.sets(moments, max_size=6))))
    return Wishes((row, Row("loudness", marks)), LENGTH)


def says(row, t):
    k = row.before(t)
    return None if k < 0 else row.number(k, t)


@tried(60)
@given(songs())
def test_its_own_marks_are_all_there(wishes):
    out = unfolded(wishes)
    row, plain = out.wishes.row("loudness"), wishes.row("loudness")
    own = [mark for k, mark in enumerate(row.marks) if out.origin(row, k).kind == "own"]
    assert tuple(own) == plain.marks
    assert [mark.at for mark in row.marks] == sorted({mark.at for mark in row.marks})
    assert unfolded(wishes) == out


@tried(60)
@given(songs())
def test_a_return_says_what_the_first_time_said(wishes):
    """Where nothing is asked for in the return itself, no mark is for the first time only, and no glide runs from one section to another."""
    plain, found = wishes.row("loudness"), sections(wishes)
    home = [next((one for one in found if one.start <= mark.at < one.end), None) for mark in plain.marks]
    kept = [mark for k, mark in enumerate(plain.marks) if not mark.here and (home[k] is None or home[k].first is None)]
    kept = tuple(Mark(m.at, m.value, glide=m.glide and k + 1 < len(kept) and all(not m.at < one.start <= kept[k + 1].at for one in found))
                 for k, m in enumerate(kept))
    wishes = wishes.put(Row("loudness", kept))
    row = unfolded(wishes).wishes.row("loudness")
    for one in found:
        for base in times(one):
            t = 0.5
            while base + t < min(one.end, base + one.first.end - one.first.start):
                assert (says(row, base + t) or 0) == pytest.approx(says(row, one.first.start + t) or 0, abs=0.01)          # (a glide may arrive 1 ms early)
                t += 1


@tried(60)
@given(songs(), st.lists(st.integers(1, 40), min_size=60, max_size=60))
def test_returns_last_as_many_beats(wishes, lengths):
    """Wherever the beats lie. One that begins its first time anew again and again takes the clock's beat now and then: after each so many
    times, the more the longer they are."""
    ends = [sum(lengths[:k]) / sum(lengths) * LENGTH for k in range(61)]
    ties = unfolded(wishes).ties

    def nearest(t):
        return min(range(61), key=lambda k: abs(ends[k] - t))

    def beat(t):
        return falls(t, {}, ties, nearest)

    for one in sections(wishes):
        for k, (a, b) in enumerate(zip(times(one), times(one)[1:])):
            often = max(1, (one.first.end - one.first.start) // OFTEN)
            assert beat(b) == (nearest(b) if k % (often + 1) == often else beat(a) + beat(one.first.end) - beat(one.first.start))
